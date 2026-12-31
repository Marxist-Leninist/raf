#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified Zero-Restart Hotload Controller & Operator CLI for AGILLM-3 700M (SF46.3 + v5.0 GuardedControl).

Supports atomic micro==0 step-boundary hotloading across all three Jetson control channels:
  1. SF46.3 Forever-LR Governor (15 fields) via control/lr_hotload.json (HotloadLRController ABI)
  2. SF46.3 Extended Rattle Trainer (5 fields) via control/rattle_hotload.json (TrainerHotloadController ABI):
       gate_lr, lambda_seq_mono, mono_margin, schedule (fast2/fast2_k6/deep2), grad_clip
  3. Universal GuardedControl policy channel (SF46.3 & v5.0 Dory2-ELR) via control/request.json:
       --policy-lr-scale (0.25..1.0), --policy-log-every (int >= 1)

Anti-self-lock design (Owner policy 2026-12-29):
  - Never locks out operator/agent recovery: supports monotone revision OR explicit --force override.
  - Rejects malformed/out-of-range requests cleanly and unlinks the pending file without stalling training.
  - Every applied or rejected request is appended to control/rattle_revisions.jsonl with UTC timestamp.

Examples:
  rattle_hotload_ctl.py status
  rattle_hotload_ctl.py set --lr-trunk-max 7.5e-5 --gate-lr 2.8e-3 --wait 60
  rattle_hotload_ctl.py set --mode manual --lr-trunk 3.5e-5 --lr-loop 5.0e-4 --wait 60
  rattle_hotload_ctl.py set --policy-lr-scale 0.85 --wait 60
  rattle_hotload_ctl.py reset --wait 60
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Optional, Tuple

DEFAULT_CONTROL_DIR = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain/rattle_train_v3_20261230/control")

SCHEDULES: Dict[str, Tuple[list[int], list[int]]] = {
    "fast2": ([1, 1, 2, 4], [1, 2, 2, 6]),
    "fast2_k6": ([1, 2, 4, 6], [1, 2, 4, 6]),
    "deep2": ([1, 2, 4, 6], [2, 4, 6, 6]),
}

LR_FIELDS = (
    "mode", "lr_trunk", "lr_loop", "lr_scale",
    "lr_trunk_min", "lr_trunk_max", "lr_loop_min", "lr_loop_max",
    "slew_up_pct", "slew_down_pct", "gamma_min", "gamma_max",
    "grad_accum_mult", "bridge_min_cos", "k_gov",
)

TRAINER_BOUNDS: Dict[str, Tuple[float, float]] = {
    "gate_lr": (1.0e-5, 2.0e-2),
    "lambda_seq_mono": (0.0, 2.0),
    "mono_margin": (0.0, 0.25),
    "grad_clip": (0.25, 20.0),
}

TRAINER_FIELDS = ("gate_lr", "lambda_seq_mono", "mono_margin", "schedule", "grad_clip")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".rctl-", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), 0o600)
            json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def append_jsonl(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(doc, sort_keys=True, allow_nan=False) + "\n")
        f.flush()


@dataclass
class TrainerHotloadConfig:
    gate_lr: float = 2.5e-3
    lambda_seq_mono: float = 0.55
    mono_margin: float = 0.03
    schedule: str = "fast2"
    grad_clip: float = 2.0
    revision: int = 0


class TrainerHotloadController:
    """Step-boundary (micro==0) zero-restart hotloader for trainer controls.

    100% anti-self-lock: malformed or out-of-range pending files are logged, rejected, and unlinked;
    valid revisions with revision > current OR force=True always apply cleanly at micro==0.
    """

    def __init__(self, control_dir: Path, cfg: TrainerHotloadConfig):
        self.control_dir = Path(control_dir)
        self.cfg = cfg
        self.live_path = self.control_dir / "rattle_live.json"
        self.pending_path = self.control_dir / "rattle_hotload.json"
        self.events_path = self.control_dir / "rattle_revisions.jsonl"

    def publish_live(self, step: int, extra: Optional[Dict[str, Any]] = None) -> None:
        doc = {
            "ts": _utc_now(),
            "step": int(step),
            "revision": int(self.cfg.revision),
            "config": asdict(self.cfg),
        }
        if extra:
            doc["extra"] = extra
        atomic_write_json(self.live_path, doc)

    def _consume_pending(self) -> None:
        try:
            self.pending_path.unlink(missing_ok=True)
        except OSError:
            pass

    def poll_and_apply(self, step: int, micro: int = 0) -> Optional[dict]:
        if micro != 0 or not self.pending_path.is_file():
            return None

        try:
            req = json.loads(self.pending_path.read_text(encoding="utf-8"))
            if not isinstance(req, dict):
                raise ValueError("pending payload must be a JSON object")
        except Exception as e:
            rcpt = {
                "ts": _utc_now(), "step": int(step), "micro": int(micro),
                "revision": int(self.cfg.revision), "accepted": False,
                "error": f"malformed JSON: {e}", "config": asdict(self.cfg),
            }
            append_jsonl(self.events_path, rcpt)
            self._consume_pending()
            return rcpt

        after_step = int(req.get("after_step", 0))
        if int(step) < after_step:
            return None

        force = bool(req.get("force", False))
        try:
            req_rev = int(req.get("revision", self.cfg.revision + 1))
        except (TypeError, ValueError):
            req_rev = -1

        if (not force) and req_rev <= self.cfg.revision:
            rcpt = {
                "ts": _utc_now(), "step": int(step), "micro": int(micro),
                "revision": req_rev, "accepted": False,
                "error": f"non-monotone revision {req_rev} <= {self.cfg.revision} (pass force=true to override)",
                "config": asdict(self.cfg),
            }
            append_jsonl(self.events_path, rcpt)
            self._consume_pending()
            return rcpt

        patch = req.get("set")
        if not isinstance(patch, dict) or not patch:
            rcpt = {
                "ts": _utc_now(), "step": int(step), "micro": int(micro),
                "revision": req_rev, "accepted": False,
                "error": "missing non-empty 'set' dictionary",
                "config": asdict(self.cfg),
            }
            append_jsonl(self.events_path, rcpt)
            self._consume_pending()
            return rcpt

        validated: Dict[str, Any] = {}
        for k, v in patch.items():
            if k not in TRAINER_FIELDS:
                rcpt = {
                    "ts": _utc_now(), "step": int(step), "micro": int(micro),
                    "revision": req_rev, "accepted": False,
                    "error": f"unknown trainer hotload field: {k}",
                    "config": asdict(self.cfg),
                }
                append_jsonl(self.events_path, rcpt)
                self._consume_pending()
                return rcpt
            if k == "schedule":
                if not isinstance(v, str) or v not in SCHEDULES:
                    rcpt = {
                        "ts": _utc_now(), "step": int(step), "micro": int(micro),
                        "revision": req_rev, "accepted": False,
                        "error": f"invalid schedule {v!r}; allowed={sorted(SCHEDULES)}",
                        "config": asdict(self.cfg),
                    }
                    append_jsonl(self.events_path, rcpt)
                    self._consume_pending()
                    return rcpt
                validated[k] = v
            else:
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    fv = float("nan")
                lo, hi = TRAINER_BOUNDS[k]
                if not math.isfinite(fv) or fv < lo or fv > hi:
                    rcpt = {
                        "ts": _utc_now(), "step": int(step), "micro": int(micro),
                        "revision": req_rev, "accepted": False,
                        "error": f"field {k}={v!r} out of finite bounds [{lo}, {hi}]",
                        "config": asdict(self.cfg),
                    }
                    append_jsonl(self.events_path, rcpt)
                    self._consume_pending()
                    return rcpt
                validated[k] = fv

        for k, v in validated.items():
            setattr(self.cfg, k, v)
        self.cfg.revision = max(self.cfg.revision + 1, req_rev)
        self.publish_live(step)
        rcpt = {
            "ts": _utc_now(), "step": int(step), "micro": int(micro),
            "revision": int(self.cfg.revision), "accepted": True,
            "forced": force, "applied": validated, "config": asdict(self.cfg),
        }
        append_jsonl(self.events_path, rcpt)
        self._consume_pending()
        return rcpt


def _read_json_if(p: Path) -> Optional[dict]:
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _queue_policy_request(cdir: Path, policy_patch: dict, after_step: Optional[int]) -> dict:
    """Queue a validated control_v3 request.json under control/lock (works on both v5.0 & SF46.3)."""
    lock_p = cdir / "lock"
    live_p = cdir / "live.json"
    req_p = cdir / "request.json"
    with lock_p.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        st = _read_json_if(live_p)
        if not st:
            raise RuntimeError(f"control_v3 live.json missing at {live_p}")
        if req_p.exists():
            raise RuntimeError(f"another control_v3 request is pending at {req_p}")
        if "lr_scale" in policy_patch:
            ls = float(policy_patch["lr_scale"])
            if not math.isfinite(ls) or ls < 0.25 or ls > 1.0:
                raise ValueError(f"policy lr_scale={ls} out of GuardedControl bounds [0.25, 1.0]")
        if "log_every" in policy_patch:
            le = int(policy_patch["log_every"])
            if le < 1 or le > 1000:
                raise ValueError(f"policy log_every={le} out of bounds [1, 1000]")
        cur_step = int(st["step"])
        target = after_step if after_step is not None else cur_step + 4
        if target <= cur_step:
            target = cur_step + 2
        req = {
            "revision": int(st["revision"]) + 1,
            "after_step": target,
            "action": "apply",
            "set": policy_patch,
        }
        atomic_write_json(req_p, req)
        return req


def _wait_for_revisions(
    cdir: Path,
    target_lr_rev: Optional[int],
    target_rt_rev: Optional[int],
    target_pol_rev: Optional[int],
    timeout_s: float,
) -> dict:
    deadline = time.monotonic() + max(1.0, timeout_s)
    lr_live = cdir / "lr_live.json"
    rt_live = cdir / "rattle_live.json"
    pol_live = cdir / "live.json"
    while time.monotonic() < deadline:
        lr_doc = _read_json_if(lr_live) or {}
        rt_doc = _read_json_if(rt_live) or {}
        pol_doc = _read_json_if(pol_live) or {}
        lr_done = (target_lr_rev is None) or (int(lr_doc.get("revision", -1)) >= target_lr_rev)
        rt_done = (target_rt_rev is None) or (int(rt_doc.get("revision", -1)) >= target_rt_rev)
        pol_done = (target_pol_rev is None) or (int(pol_doc.get("revision", -1)) >= target_pol_rev)
        if lr_done and rt_done and pol_done:
            out: Dict[str, Any] = {"applied": True}
            if target_lr_rev is not None:
                lr_ev = cdir / "lr_revisions.jsonl"
                out["lr_receipt"] = json.loads(lr_ev.read_text().splitlines()[-1]) if lr_ev.is_file() else lr_doc
            if target_rt_rev is not None:
                rt_ev = cdir / "rattle_revisions.jsonl"
                out["rattle_receipt"] = json.loads(rt_ev.read_text().splitlines()[-1]) if rt_ev.is_file() else rt_doc
            if target_pol_rev is not None:
                out["policy_live"] = pol_doc
            return out
        time.sleep(0.5)
    return {
        "applied": False,
        "timeout_s": timeout_s,
        "lr_live_rev": (_read_json_if(lr_live) or {}).get("revision"),
        "rattle_live_rev": (_read_json_if(rt_live) or {}).get("revision"),
        "policy_live_rev": (_read_json_if(pol_live) or {}).get("revision"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified zero-restart LR + Rattle trainer + GuardedControl hotload CLI")
    ap.add_argument("--control-dir", type=Path, default=DEFAULT_CONTROL_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show live policy, LR governor, and Rattle trainer hotload state")
    sub.add_parser("history", help="Show recent LR, Rattle, and policy hotload receipts")

    p_set = sub.add_parser("set", help="Submit atomic micro==0 step-boundary hotload patch")
    p_set.add_argument("--after-step", type=int, default=None)
    p_set.add_argument("--force", action="store_true", help="Anti-self-lock revision override for trainer hotload")
    p_set.add_argument("--wait", type=float, default=0.0, help="Wait up to N seconds for live step-boundary receipt")
    # SF46.3 LR governor fields (lr_hotload.json)
    p_set.add_argument("--mode", choices=("governor", "manual", "hybrid", "wsd"))
    p_set.add_argument("--lr-trunk", type=float)
    p_set.add_argument("--lr-loop", type=float)
    p_set.add_argument("--lr-scale", type=float)
    p_set.add_argument("--lr-trunk-min", type=float)
    p_set.add_argument("--lr-trunk-max", type=float)
    p_set.add_argument("--lr-loop-min", type=float)
    p_set.add_argument("--lr-loop-max", type=float)
    p_set.add_argument("--slew-up-pct", type=float)
    p_set.add_argument("--slew-down-pct", type=float)
    p_set.add_argument("--gamma-min", type=float)
    p_set.add_argument("--gamma-max", type=float)
    p_set.add_argument("--grad-accum-mult", type=int, choices=(1, 2, 4))
    p_set.add_argument("--bridge-min-cos", type=float)
    p_set.add_argument("--k-gov", type=int)
    # SF46.3 extended trainer fields (rattle_hotload.json)
    p_set.add_argument("--gate-lr", type=float)
    p_set.add_argument("--lambda-seq-mono", type=float)
    p_set.add_argument("--mono-margin", type=float)
    p_set.add_argument("--schedule", choices=tuple(sorted(SCHEDULES.keys())))
    p_set.add_argument("--grad-clip", type=float)
    # Universal GuardedControl fields (control_v3 request.json -> works on v5.0 & SF46.3)
    p_set.add_argument("--policy-lr-scale", type=float, help="Live lr_scale (0.25..1.0) via GuardedControl")
    p_set.add_argument("--policy-log-every", type=int, help="Live log_every via GuardedControl")

    p_rst = sub.add_parser("reset", help="Anti-self-lock reset of LR governor & trainer controls to SF46.3 defaults")
    p_rst.add_argument("--wait", type=float, default=0.0)

    args = ap.parse_args()
    cdir: Path = args.control_dir

    if args.cmd == "status":
        print(json.dumps({
            "control_dir": str(cdir),
            "policy_live": _read_json_if(cdir / "live.json"),
            "lr_live": _read_json_if(cdir / "lr_live.json"),
            "rattle_live": _read_json_if(cdir / "rattle_live.json"),
        }, indent=2))
        return 0

    if args.cmd == "history":
        def tail_jsonl(p: Path, n: int = 10):
            if not p.is_file():
                return []
            return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines()[-n:] if ln.strip()]
        print(json.dumps({
            "lr_revisions": tail_jsonl(cdir / "lr_revisions.jsonl"),
            "rattle_revisions": tail_jsonl(cdir / "rattle_revisions.jsonl"),
            "policy_revisions": tail_jsonl(cdir / "revisions.jsonl"),
        }, indent=2))
        return 0

    lr_live = _read_json_if(cdir / "lr_live.json") or {}
    rt_live = _read_json_if(cdir / "rattle_live.json") or {}
    pol_live = _read_json_if(cdir / "live.json") or {}
    cur_lr_rev = int(lr_live.get("revision", 0))
    cur_rt_rev = int(rt_live.get("revision", 0))
    cur_step = int(pol_live.get("step", lr_live.get("step", rt_live.get("step", 0))))

    if args.cmd == "reset":
        lr_req = {
            "revision": cur_lr_rev + 1,
            "after_step": cur_step,
            "set": {
                "mode": "governor",
                "lr_scale": 1.0,
                "lr_trunk_min": 1.2e-5,
                "lr_trunk_max": 7.0e-5,
                "lr_loop_min": 8.0e-5,
                "lr_loop_max": 6.0e-4,
                "slew_up_pct": 5.0,
                "slew_down_pct": 15.0,
                "gamma_min": 0.06,
                "gamma_max": 0.65,
                "grad_accum_mult": 4,
            },
        }
        rt_req = {
            "revision": cur_rt_rev + 1,
            "after_step": cur_step,
            "force": True,
            "set": {
                "gate_lr": 2.5e-3,
                "lambda_seq_mono": 0.55,
                "mono_margin": 0.03,
                "schedule": "fast2",
                "grad_clip": 2.0,
            },
        }
        atomic_write_json(cdir / "lr_hotload.json", lr_req)
        atomic_write_json(cdir / "rattle_hotload.json", rt_req)
        out: Dict[str, Any] = {"ok": True, "queued_lr": lr_req, "queued_rattle": rt_req}
        if args.wait > 0.0:
            out["wait_result"] = _wait_for_revisions(cdir, lr_req["revision"], rt_req["revision"], None, args.wait)
        print(json.dumps(out, indent=2))
        return 0

    lr_patch = {f: getattr(args, f) for f in LR_FIELDS if getattr(args, f, None) is not None}
    rt_patch = {f: getattr(args, f) for f in TRAINER_FIELDS if getattr(args, f, None) is not None}
    pol_patch: Dict[str, Any] = {}
    if args.policy_lr_scale is not None:
        pol_patch["lr_scale"] = float(args.policy_lr_scale)
    if args.policy_log_every is not None:
        pol_patch["log_every"] = int(args.policy_log_every)

    if not lr_patch and not rt_patch and not pol_patch:
        print("Error: specify at least one LR, trainer, or GuardedControl parameter to hotload", file=sys.stderr)
        return 2

    after_step = args.after_step if args.after_step is not None else cur_step
    out = {"ok": True}
    target_lr_rev = None
    target_rt_rev = None
    target_pol_rev = None

    if lr_patch:
        lr_req = {"revision": cur_lr_rev + 1, "after_step": after_step, "set": lr_patch}
        atomic_write_json(cdir / "lr_hotload.json", lr_req)
        out["queued_lr"] = lr_req
        target_lr_rev = lr_req["revision"]
    if rt_patch:
        rt_req = {"revision": cur_rt_rev + 1, "after_step": after_step, "force": bool(args.force), "set": rt_patch}
        atomic_write_json(cdir / "rattle_hotload.json", rt_req)
        out["queued_rattle"] = rt_req
        target_rt_rev = rt_req["revision"]
    if pol_patch:
        pol_req = _queue_policy_request(cdir, pol_patch, args.after_step)
        out["queued_policy"] = pol_req
        target_pol_rev = pol_req["revision"]

    if args.wait > 0.0:
        out["wait_result"] = _wait_for_revisions(cdir, target_lr_rev, target_rt_rev, target_pol_rev, args.wait)

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
