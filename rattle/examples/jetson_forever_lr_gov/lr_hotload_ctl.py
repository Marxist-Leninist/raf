#!/usr/bin/env python3
"""Operator & Agent CLI for Zero-Restart Live LR Hotloading on AGILLM-3 700M.

Examples:
  lr_hotload_ctl.py status
  lr_hotload_ctl.py set --mode manual --lr-trunk 5.5e-5 --lr-loop 2.5e-4
  lr_hotload_ctl.py set --mode governor --lr-trunk-max 1.5e-4 --slew-up-pct 5.0
  lr_hotload_ctl.py set --gamma-min 0.10 --grad-accum-mult 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

DEFAULT_CONTROL_DIR = Path("/mnt/jetson-ssd/agillm3-700m-looped-pretrain/rattle_train_v3_20261230/control")


def atomic_write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".lrctl-", dir=str(path.parent))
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Live step-boundary LR & governor hotload CLI")
    ap.add_argument("--control-dir", type=Path, default=DEFAULT_CONTROL_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show live LR governor state")
    sub.add_parser("history", help="Show recent LR hotload receipts")

    p_set = sub.add_parser("set", help="Submit atomic step-boundary LR hotload patch")
    p_set.add_argument("--after-step", type=int, default=None)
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

    args = ap.parse_args()
    cdir: Path = args.control_dir
    live = cdir / "lr_live.json"
    pending = cdir / "lr_hotload.json"
    events = cdir / "lr_revisions.jsonl"

    if args.cmd == "status":
        if not live.is_file():
            print(json.dumps({"ok": False, "error": f"{live} not found"}))
            return 1
        print(live.read_text(encoding="utf-8"))
        return 0

    if args.cmd == "history":
        if not events.is_file():
            print("[]")
            return 0
        lines = events.read_text(encoding="utf-8").splitlines()[-20:]
        print("\n".join(lines))
        return 0

    cur_rev = 0
    cur_step = 0
    if live.is_file():
        st = json.loads(live.read_text(encoding="utf-8"))
        cur_rev = int(st.get("revision", 0))
        cur_step = int(st.get("step", 0))

    patch = {}
    for field in (
        "mode", "lr_trunk", "lr_loop", "lr_scale",
        "lr_trunk_min", "lr_trunk_max", "lr_loop_min", "lr_loop_max",
        "slew_up_pct", "slew_down_pct", "gamma_min", "gamma_max",
        "grad_accum_mult", "bridge_min_cos", "k_gov",
    ):
        val = getattr(args, field, None)
        if val is not None:
            patch[field] = val
    if not patch:
        print("Error: specify at least one parameter to hotload", file=sys.stderr)
        return 2

    req = {
        "revision": cur_rev + 1,
        "after_step": args.after_step if args.after_step is not None else cur_step,
        "set": patch,
    }
    atomic_write(pending, req)
    print(json.dumps({"ok": True, "queued": req, "pending_path": str(pending)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
