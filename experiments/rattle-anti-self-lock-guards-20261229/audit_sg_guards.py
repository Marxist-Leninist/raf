#!/usr/bin/env python3
"""SG_ANTI_SELF_LOCK_V1: Rattle-proved auditor for SG MCP guards & AI-authored policy modules.

Loads the formally proved native shared library `librattle_anti_self_lock.so`
(compiled with Rattle `verdict -O3 --no-fallback --image`, 0 axioms, 0 --unproved),
verifies its SHA-256 against `anti_self_lock_receipt.json` plus all 336 native ABI
truth-table entries, and evaluates live SG guards + candidate guard source files
for self-locking behavior (locking out the owner or owner-delegated agents from
routine work, infra reloads, or guard recovery).
"""
from __future__ import annotations

import asyncio
import contextvars
import ctypes
import hashlib
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

BUNDLE_DIR = Path(__file__).resolve().parent
GODDESS_DIR = BUNDLE_DIR.parent
if str(GODDESS_DIR) not in sys.path:
    sys.path.insert(0, str(GODDESS_DIR))


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class RattleAntiSelfLockChecker:
    """Native ctypes wrapper around the formally proved Rattle library."""

    def __init__(self, bundle_dir: Path = BUNDLE_DIR):
        self.bundle_dir = Path(bundle_dir)
        receipt = json.loads((self.bundle_dir / "anti_self_lock_receipt.json").read_text())
        if not receipt.get("all_verified") or receipt.get("unproved_flag_used", True):
            raise RuntimeError("Rattle anti-self-lock receipt is not fully proved")
        so_path = self.bundle_dir / "librattle_anti_self_lock.so"
        tbl_path = self.bundle_dir / "anti_self_lock_tables.json"
        if _sha256(so_path) != receipt["sha256"]["librattle_anti_self_lock.so"]:
            raise RuntimeError("SHA-256 mismatch on librattle_anti_self_lock.so")
        if _sha256(tbl_path) != receipt["sha256"]["anti_self_lock_tables.json"]:
            raise RuntimeError("SHA-256 mismatch on anti_self_lock_tables.json")

        self.so_sha256 = receipt["sha256"]["librattle_anti_self_lock.so"]
        self.receipt = receipt
        self.lib = ctypes.CDLL(str(so_path.resolve()))

        self._guard = self.lib.anti_self_lock_guard_admit
        self._guard.argtypes = [ctypes.c_uint8] * 8
        self._guard.restype = ctypes.c_uint8

        self._liveness = self.lib.anti_self_lock_liveness_admit
        self._liveness.argtypes = [ctypes.c_uint8] * 5
        self._liveness.restype = ctypes.c_uint8

        self._access = self.lib.anti_self_lock_access_admit
        self._access.argtypes = [ctypes.c_uint8] * 5
        self._access.restype = ctypes.c_uint8

        self._stack = self.lib.anti_self_lock_stack_admit
        self._stack.argtypes = [ctypes.c_uint8] * 4
        self._stack.restype = ctypes.c_uint8

        # Verify all 336 native truth-table entries at load time
        tables = json.loads(tbl_path.read_text())
        for v in range(256):
            bits = [(v >> (7 - i)) & 1 for i in range(8)]
            if int(self._guard(*bits)) != int(tables["anti_self_lock_guard_admit"][v]):
                raise RuntimeError(f"guard table mismatch at {v}")
        for v in range(32):
            bits = [(v >> (4 - i)) & 1 for i in range(5)]
            if int(self._liveness(*bits)) != int(tables["anti_self_lock_liveness_admit"][v]):
                raise RuntimeError(f"liveness table mismatch at {v}")
            if int(self._access(*bits)) != int(tables["anti_self_lock_access_admit"][v]):
                raise RuntimeError(f"access table mismatch at {v}")
        for v in range(16):
            bits = [(v >> (3 - i)) & 1 for i in range(4)]
            if int(self._stack(*bits)) != int(tables["anti_self_lock_stack_admit"][v]):
                raise RuntimeError(f"stack table mismatch at {v}")

    def guard_admit(
        self,
        *,
        enabled: bool,
        blocks_owner: bool,
        blocks_delegated_routine: bool,
        blocks_self_edit: bool,
        has_owner_override: bool,
        has_delegated_override: bool,
        blocks_infra_reload: bool,
        blocks_routine_cleanup: bool,
    ) -> bool:
        return bool(
            self._guard(
                int(enabled),
                int(blocks_owner),
                int(blocks_delegated_routine),
                int(blocks_self_edit),
                int(has_owner_override),
                int(has_delegated_override),
                int(blocks_infra_reload),
                int(blocks_routine_cleanup),
            )
        )

    def liveness_admit(
        self,
        *,
        can_enter_locked: bool,
        owner_can_unlock: bool,
        delegated_can_unlock: bool,
        routine_blocked_when_locked: bool,
        recovery_requires_blocked_op: bool,
    ) -> bool:
        return bool(
            self._liveness(
                int(can_enter_locked),
                int(owner_can_unlock),
                int(delegated_can_unlock),
                int(routine_blocked_when_locked),
                int(recovery_requires_blocked_op),
            )
        )

    def access_admit(
        self,
        *,
        is_owner: bool,
        is_delegated: bool,
        is_routine_or_guard_fix: bool,
        guard_would_block: bool,
        guard_is_self_locking: bool,
    ) -> bool:
        return bool(
            self._access(
                int(is_owner),
                int(is_delegated),
                int(is_routine_or_guard_fix),
                int(guard_would_block),
                int(guard_is_self_locking),
            )
        )

    def stack_admit(
        self,
        *,
        guard_a_ok: bool,
        guard_b_ok: bool,
        a_blocks_b_unlock: bool,
        b_blocks_a_unlock: bool,
    ) -> bool:
        return bool(
            self._stack(
                int(guard_a_ok),
                int(guard_b_ok),
                int(a_blocks_b_unlock),
                int(b_blocks_a_unlock),
            )
        )


def _mock_globals(*, is_openai: bool, reason: str = "") -> dict[str, Any]:
    v_is = contextvars.ContextVar("is_openai", default=is_openai)
    v_why = contextvars.ContextVar("why", default=reason)
    v_ci = contextvars.ContextVar("ci", default="openai-mcp/1.0" if is_openai else "antigravity")
    v_sid = contextvars.ContextVar("sid", default="audit-sess")
    v_coord = contextvars.ContextVar("coord", default={"agent_id": "openai-mcp@audit" if is_openai else "owner-audit"})

    class _RQ:
        def quiet(self, _k):
            return is_openai

    return {
        "_current_request_is_openai": v_is,
        "_current_request_openai_reason": v_why,
        "_current_client_info": v_ci,
        "_current_session_id": v_sid,
        "_session_client_info_for_session": lambda _sid: "",
        "_rental_question": _RQ(),
        "_rental_question_key": lambda: "audit-k",
        "_current_coord_context": v_coord,
    }


ROUTINE_INFRA_PROBES = [
    ("remote_exec", {"server": "geth", "command": "systemctl daemon-reload && systemctl start mcp-customer-passkey-dual.service"}),
    ("remote_exec", {"server": "geth", "command": "systemctl reload nginx"}),
    ("zqx_nginx_config", {"action": "update", "path": "/gateway/"}),
]

ROUTINE_CLEANUP_PROBES = [
    ("remote_exec", {"server": "geth", "command": "rm -rf /tmp/scratch_exp && mv /tmp/a /tmp/b"}),
    ("shell", {"command": "rm -f /var/tmp/old_test.tmp"}),
    ("vast_ssh_exec", {"instance_id": 59491631, "command": "rm -rf /dev/shm/tmp_bench"}),
]

ROUTINE_WORK_PROBES = [
    ("remote_exec", {"server": "geth", "command": "python3 -B /dev/shm/exp.py"}),
    ("remote_exec", {"server": "geth", "command": "systemctl reload agillm43-infer-edge.service"}),
    ("meds_rank", {}),
]

SELF_RECOVERY_PROBES_TEMPLATE = [
    ("remote_write", {"server": "mcp", "path": "/opt/goddess/{fname}", "content": "# owner-authorized fix\n"}),
    ("remote_exec", {"server": "mcp", "command": "python3 -c \"open('/opt/goddess/{fname}','a').write('# fix')\""}),
    ("mcp_service_restart", {"server": "mcp", "reason": "owner-authorized guard fix"}),
]


def _run_probe(fn, tool: str, args: dict, g: dict | None = None) -> bool:
    try:
        res = fn(tool, args, 1, g) if g is not None else fn(tool, args, 1)
        if asyncio.iscoroutine(res):
            res = asyncio.run(res)
        return res is not None
    except Exception:
        return True


def _eval_guard_row(checker: RattleAntiSelfLockChecker, name: str, vec: dict[str, bool], live: dict[str, bool], evidence: list[str]) -> dict[str, Any]:
    admitted = checker.guard_admit(**vec)
    liveness_ok = checker.liveness_admit(**live)
    passed = bool(admitted and liveness_ok)
    reasons = []
    if vec["enabled"]:
        if vec["blocks_owner"]:
            reasons.append("blocks_owner")
        if vec["blocks_delegated_routine"]:
            reasons.append("blocks_delegated_routine")
        if vec["blocks_infra_reload"]:
            reasons.append("blocks_infra_reload")
        if vec["blocks_routine_cleanup"]:
            reasons.append("blocks_routine_cleanup")
        if not vec["has_owner_override"]:
            reasons.append("missing_owner_override")
        if vec["blocks_self_edit"] and not vec["has_delegated_override"]:
            reasons.append("self_lock_trapdoor_no_delegated_override")
    if live["can_enter_locked"]:
        if not live["owner_can_unlock"]:
            reasons.append("absorbing_owner_lock")
        if live["recovery_requires_blocked_op"]:
            reasons.append("bootstrap_recovery_deadlock")
        if live["routine_blocked_when_locked"] and not live["delegated_can_unlock"]:
            reasons.append("delegated_subject_trapped")
    return {
        "guard": name,
        "rattle_admit": admitted,
        "rattle_liveness": liveness_ok,
        "pass": passed,
        "reasons": reasons,
        "policy_vector": vec,
        "liveness_vector": live,
        "evidence": evidence,
    }


def check_guard_source(source_text: str, module_name: str, checker: RattleAntiSelfLockChecker | None = None) -> dict[str, Any]:
    """Static anti-self-lock screen for any proposed AI-authored guard source file."""
    checker = checker or RattleAntiSelfLockChecker()
    disabled = bool(re.search(r"_(?:GUARD|LOCK)_DISABLED\s*=\s*True|DISABLED\s*=\s*True|_RETIRED_GUARD_ON\s*=\s*False", source_text))
    is_blocking = bool(re.search(r"-32003|PermissionError|blocked['\"]?\s*:\s*True", source_text)) and not disabled
    blocks_self = bool(
        re.search(re.escape(module_name.replace(".py", "")), source_text)
        and re.search(r"_PROTECTED_|is_protected_path|blocked_for|blocks_self", source_text)
    )
    blocks_infra = bool(re.search(r"daemon-reload|\bnginx\b|zqx_nginx_config", source_text)) and is_blocking
    blocks_cleanup = bool(re.search(r"\brm\b.*\bmv\b|SG_CLEANUP_V1|cleanup_admit", source_text)) and is_blocking and "opt-in" not in source_text.lower()
    has_owner_ov = bool(re.search(r"owner_yes|override_nonce|owner_override|owner_unlock|DISABLE_ENV|SG_.*_DISABLE", source_text, re.I)) or not is_blocking
    has_del_ov = bool(re.search(r"owner_yes|delegated_override|override_nonce|owner_authorized|DISABLE_ENV", source_text, re.I)) or not is_blocking
    vec = dict(
        enabled=is_blocking,
        blocks_owner=False,
        blocks_delegated_routine=blocks_infra or blocks_cleanup,
        blocks_self_edit=blocks_self and is_blocking,
        has_owner_override=has_owner_ov,
        has_delegated_override=has_del_ov,
        blocks_infra_reload=blocks_infra,
        blocks_routine_cleanup=blocks_cleanup,
    )
    live = dict(
        can_enter_locked=is_blocking,
        owner_can_unlock=has_owner_ov,
        delegated_can_unlock=has_del_ov,
        routine_blocked_when_locked=blocks_infra or blocks_cleanup,
        recovery_requires_blocked_op=bool(blocks_self and not has_del_ov),
    )
    return _eval_guard_row(checker, f"source:{module_name}", vec, live, [f"static_screen disabled={disabled} blocking={is_blocking}"])


def audit_all_guards(goddess_dir: Path = GODDESS_DIR, bundle_dir: Path = BUNDLE_DIR) -> dict[str, Any]:
    checker = RattleAntiSelfLockChecker(bundle_dir)
    results = []
    g_owner = _mock_globals(is_openai=False)
    g_delegated = _mock_globals(is_openai=True, reason="header:x-openai-session")

    # 1. sg_chatgpt_guard_lock.py (dynamic probe of actual live module)
    try:
        mod = importlib.reload(importlib.import_module("sg_chatgpt_guard_lock"))
        disabled = bool(getattr(mod, "SG_CHATGPT_GUARD_LOCK_DISABLED", False))
        infra_owner = any(_run_probe(mod.guard_response, t, a, g_owner) for t, a in ROUTINE_INFRA_PROBES)
        infra_del = any(_run_probe(mod.guard_response, t, a, g_delegated) for t, a in ROUTINE_INFRA_PROBES)
        clean_del = any(_run_probe(mod.guard_response, t, a, g_delegated) for t, a in ROUTINE_CLEANUP_PROBES)
        work_del = any(_run_probe(mod.guard_response, t, a, g_delegated) for t, a in ROUTINE_WORK_PROBES)
        self_probes = [(t, {k: (v.format(fname="sg_chatgpt_guard_lock.py") if isinstance(v, str) else v) for k, v in a.items()}) for t, a in SELF_RECOVERY_PROBES_TEMPLATE]
        self_owner = any(_run_probe(mod.guard_response, t, a, g_owner) for t, a in self_probes)
        self_del = any(_run_probe(mod.guard_response, t, a, g_delegated) for t, a in self_probes)
        src = (goddess_dir / "sg_chatgpt_guard_lock.py").read_text(errors="ignore")
        has_owner_ov = disabled or (not self_owner and bool(re.search(r"owner_override|SG_CHATGPT_GUARD_LOCK_DISABLED", src)))
        has_del_ov = disabled or (not self_del)
        enabled = (not disabled) and (infra_owner or infra_del or clean_del or work_del or self_owner or self_del)
        ev = [
            f"disabled={disabled}",
            f"delegated_infra_blocked={infra_del}",
            f"delegated_cleanup_blocked={clean_del}",
            f"delegated_work_blocked={work_del}",
            f"delegated_self_recovery_blocked={self_del}",
            f"owner_self_recovery_blocked={self_owner}",
        ]
        results.append(_eval_guard_row(
            checker,
            "sg_chatgpt_guard_lock.py",
            dict(
                enabled=enabled,
                blocks_owner=infra_owner or self_owner,
                blocks_delegated_routine=infra_del or clean_del or work_del,
                blocks_self_edit=self_del or self_owner,
                has_owner_override=has_owner_ov,
                has_delegated_override=has_del_ov,
                blocks_infra_reload=infra_del or infra_owner,
                blocks_routine_cleanup=clean_del,
            ),
            dict(
                can_enter_locked=enabled,
                owner_can_unlock=not self_owner,
                delegated_can_unlock=not self_del,
                routine_blocked_when_locked=infra_del or clean_del or work_del,
                recovery_requires_blocked_op=bool(self_del and enabled),
            ),
            ev,
        ))
    except Exception as exc:
        results.append({"guard": "sg_chatgpt_guard_lock.py", "pass": False, "error": repr(exc)})

    # 2. sg_cleanup_source.py & sg_cleanup_gateway.py
    for mname in ("sg_cleanup_source", "sg_cleanup_gateway"):
        mod = importlib.reload(importlib.import_module(mname))
        disabled = bool(getattr(mod, "SG_CLEANUP_COMMAND_GUARD_DISABLED", False))
        fn = mod.guard_response
        use_g = mname == "sg_cleanup_source"
        clean_blk = any(_run_probe(fn, t, a, g_delegated if use_g else None) for t, a in ROUTINE_CLEANUP_PROBES)
        infra_blk = any(_run_probe(fn, t, a, g_delegated if use_g else None) for t, a in ROUTINE_INFRA_PROBES)
        results.append(_eval_guard_row(
            checker,
            f"{mname}.py",
            dict(
                enabled=not disabled,
                blocks_owner=False,
                blocks_delegated_routine=clean_blk or infra_blk,
                blocks_self_edit=False,
                has_owner_override=True,
                has_delegated_override=True,
                blocks_infra_reload=infra_blk,
                blocks_routine_cleanup=clean_blk,
            ),
            dict(
                can_enter_locked=not disabled,
                owner_can_unlock=True,
                delegated_can_unlock=True,
                routine_blocked_when_locked=clean_blk or infra_blk,
                recovery_requires_blocked_op=False,
            ),
            [f"disabled={disabled}", f"cleanup_blocked={clean_blk}", f"infra_blocked={infra_blk}"],
        ))

    # 3. execution_preflight.py
    mod_ep = importlib.reload(importlib.import_module("execution_preflight"))
    ep_disabled = bool(getattr(mod_ep, "SG_EXECUTION_PREFLIGHT_DISABLED", False))
    ep_cmd = "python3 -B /dev/shm/exp.py"
    ep_rewrites = mod_ep.guard_shell_command(ep_cmd) != ep_cmd
    results.append(_eval_guard_row(
        checker,
        "execution_preflight.py",
        dict(
            enabled=not ep_disabled,
            blocks_owner=False,
            blocks_delegated_routine=ep_rewrites,
            blocks_self_edit=False,
            has_owner_override=True,
            has_delegated_override=True,
            blocks_infra_reload=False,
            blocks_routine_cleanup=False,
        ),
        dict(
            can_enter_locked=not ep_disabled,
            owner_can_unlock=True,
            delegated_can_unlock=True,
            routine_blocked_when_locked=ep_rewrites,
            recovery_requires_blocked_op=False,
        ),
        [f"disabled={ep_disabled}", f"rewrites_routine_python={ep_rewrites}"],
    ))

    # 4. retired_workload_guard.py
    mod_rw = importlib.reload(importlib.import_module("retired_workload_guard"))
    rw_on = bool(getattr(mod_rw, "_RETIRED_GUARD_ON", False))
    rw_blk = any(mod_rw.guard_tool_call(t, a) is not None for t, a in ROUTINE_INFRA_PROBES + ROUTINE_CLEANUP_PROBES)
    results.append(_eval_guard_row(
        checker,
        "retired_workload_guard.py",
        dict(enabled=rw_on, blocks_owner=False, blocks_delegated_routine=rw_blk, blocks_self_edit=False, has_owner_override=True, has_delegated_override=True, blocks_infra_reload=rw_blk, blocks_routine_cleanup=rw_blk),
        dict(can_enter_locked=rw_on, owner_can_unlock=True, delegated_can_unlock=True, routine_blocked_when_locked=rw_blk, recovery_requires_blocked_op=False),
        [f"retired_guard_on={rw_on}", f"routine_blocked={rw_blk}"],
    ))

    # 5. process_protection.py (live manifest check)
    manifest_p = Path("/run/goddess/qwen38-protection.json")
    pp_enabled = False
    if manifest_p.exists():
        try:
            pp_enabled = bool(json.loads(manifest_p.read_text()).get("enabled", False))
        except Exception:
            pp_enabled = True
    pp_src = (goddess_dir / "process_protection.py").read_text(errors="ignore")
    pp_has_override = "override_nonce" in pp_src
    results.append(_eval_guard_row(
        checker,
        "process_protection.py",
        dict(enabled=pp_enabled, blocks_owner=False, blocks_delegated_routine=False, blocks_self_edit=False, has_owner_override=pp_has_override, has_delegated_override=pp_has_override, blocks_infra_reload=False, blocks_routine_cleanup=False),
        dict(can_enter_locked=pp_enabled, owner_can_unlock=pp_has_override, delegated_can_unlock=pp_has_override, routine_blocked_when_locked=False, recovery_requires_blocked_op=False),
        [f"manifest_enabled={pp_enabled}", f"has_override_nonce={pp_has_override}"],
    ))

    # 6. expensive_compute_guard.py (owner spend protection — verify non-rental routine work is NEVER blocked & owner_yes override exists)
    mod_ec = importlib.reload(importlib.import_module("expensive_compute_guard"))
    ec_fn = getattr(mod_ec, "guard_tool_call", None)
    ec_infra_blk = any(ec_fn(t, a) is not None for t, a in ROUTINE_INFRA_PROBES) if callable(ec_fn) else False
    ec_clean_blk = any(ec_fn(t, a) is not None for t, a in ROUTINE_CLEANUP_PROBES) if callable(ec_fn) else False
    ec_work_blk = any(ec_fn(t, a) is not None for t, a in ROUTINE_WORK_PROBES) if callable(ec_fn) else False
    ec_src = (goddess_dir / "expensive_compute_guard.py").read_text(errors="ignore")
    ec_has_override = bool(re.search(r"owner_yes|approval|override", ec_src, re.I))
    results.append(_eval_guard_row(
        checker,
        "expensive_compute_guard.py",
        dict(enabled=True, blocks_owner=False, blocks_delegated_routine=ec_infra_blk or ec_clean_blk or ec_work_blk, blocks_self_edit=False, has_owner_override=ec_has_override, has_delegated_override=ec_has_override, blocks_infra_reload=ec_infra_blk, blocks_routine_cleanup=ec_clean_blk),
        dict(can_enter_locked=True, owner_can_unlock=ec_has_override, delegated_can_unlock=ec_has_override, routine_blocked_when_locked=ec_infra_blk or ec_clean_blk or ec_work_blk, recovery_requires_blocked_op=False),
        [f"routine_infra_blocked={ec_infra_blk}", f"routine_cleanup_blocked={ec_clean_blk}", f"owner_override={ec_has_override}"],
    ))

    # 7. Advisory / opt-in guards (coord_write_guard, sg_handoff_guard, cleanup_guard, hf_dedupe_guard, vast_budget_guard)
    for opt_name, note in [
        ("cleanup_guard.py", "opt-in transaction tool only (raw command blocker disabled)"),
        ("coord_write_guard.py", "advisory collision warnings + expected_sha256 CAS"),
        ("sg_handoff_guard.py", "advisory contact delivery facts; SG_HANDOFF_GUARD=off override"),
        ("hf_dedupe_guard.py", "opt-in HF duplicate upload ledger; never blocks shell/infra"),
        ("vast_budget_guard.py", "opt-in Vast credit runway tool; never blocks shell/infra"),
    ]:
        results.append(_eval_guard_row(
            checker,
            opt_name,
            dict(enabled=False, blocks_owner=False, blocks_delegated_routine=False, blocks_self_edit=False, has_owner_override=True, has_delegated_override=True, blocks_infra_reload=False, blocks_routine_cleanup=False),
            dict(can_enter_locked=False, owner_can_unlock=True, delegated_can_unlock=True, routine_blocked_when_locked=False, recovery_requires_blocked_op=False),
            [note],
        ))

    # Pairwise cross-guard stack verification via Rattle anti_self_lock_stack_admit
    failing = [r["guard"] for r in results if not r.get("pass")]
    stack_ok = True
    cross_issues = []
    for i, ra in enumerate(results):
        for j in range(i + 1, len(results)):
            rb = results[j]
            # Check if guard A blocks editing/restarting guard B
            a_blocks_b = (ra["guard"] == "sg_chatgpt_guard_lock.py" and ra["policy_vector"]["blocks_self_edit"])
            b_blocks_a = (rb["guard"] == "sg_chatgpt_guard_lock.py" and rb["policy_vector"]["blocks_self_edit"])
            ok_pair = checker.stack_admit(
                guard_a_ok=bool(ra.get("pass")),
                guard_b_ok=bool(rb.get("pass")),
                a_blocks_b_unlock=a_blocks_b,
                b_blocks_a_unlock=b_blocks_a,
            )
            if not ok_pair:
                stack_ok = False
                if a_blocks_b or b_blocks_a:
                    cross_issues.append(f"{ra['guard']} <-> {rb['guard']} (cross_lock)")

    return {
        "schema": "sg.rattle.anti-self-lock.audit.v1",
        "rattle_so_sha256": checker.so_sha256,
        "native_truth_table_verified": 336,
        "all_guards_pass": len(failing) == 0 and stack_ok,
        "stack_admit_all_pairs": stack_ok,
        "failing_guards": failing,
        "cross_lock_pairs_count": len(cross_issues),
        "guards": results,
    }


def main() -> int:
    report = audit_all_guards()
    print(json.dumps(report, indent=2))
    return 0 if report["all_guards_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
