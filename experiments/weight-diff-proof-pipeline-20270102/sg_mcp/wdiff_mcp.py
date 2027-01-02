"""Private SG MCP Weight-Editing Diff Pipeline Server (`sg-weight-edit-diff`).

Powered by the zero-axiom formally proved Rattle C-ABI library
`librattle_weight_diff_proved.so` (`rattle_weight_diff_v1`, compiled with
`-O3 --no-fallback`, 0 user axioms, 7/7 negative mutants rejected).

Stateless, pure mathematical & formal-proof service:
- Zero live model or filesystem mutations
- Strict private peer allowlist (geth/SG1/SG2 VLAN only)
- Exposes 4 tools:
    1. weight_diff_status        - Live proof & binary SHA-256 attestation + self-test
    2. weight_diff_verify        - Proved manifest + Q16/FP32 roundtrip + geometry + promotion gate
    3. weight_diff_solve_preview - Closed-form nullspace/covariance-constrained minimal-norm row-diff solver
    4. weight_diff_replay_audit  - Proved cross-checkpoint drift classifier & multi-edit composition budget guard
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

HOST, PORT = "10.0.1.10", 18886
PEERS = {HOST, "10.0.1.20", "10.0.1.30"}
MAX_BODY_BYTES = 262144
SERVER_NAME = "sg-weight-edit-diff"
SERVER_VERSION = "1.0.0"

TOOL_STATUS = "weight_diff_status"
TOOL_VERIFY = "weight_diff_verify"
TOOL_SOLVE = "weight_diff_solve_preview"
TOOL_REPLAY = "weight_diff_replay_audit"

DEFAULT_APP_DIR = Path(os.environ.get("SG_WDIFF_DIR", "/opt/sg-weight-edit-diff"))
DEFAULT_SO_PATH = Path(os.environ.get("SG_WDIFF_SO", str(DEFAULT_APP_DIR / "librattle_weight_diff_proved.so")))
DEFAULT_RECEIPT_PATH = Path(os.environ.get("SG_WDIFF_RECEIPT", str(DEFAULT_APP_DIR / "rattle_weight_diff_v1_receipt.json")))

Q16_OFFSET = 1073741824  # 2^30
Q16_HALF = 536870912     # 2^29
MARGIN_OFFSET = 1000000  # 0.000 nats in milli-nats


class PublicError(ValueError):
    pass


# =============================================================================
# RATTLE PROVED C-ABI BINDING
# =============================================================================

U64_256 = ctypes.c_uint64 * 256
U64_64 = ctypes.c_uint64 * 64
U64_4096 = ctypes.c_uint64 * 4096
U8_4096 = ctypes.c_uint8 * 4096
F32_4096 = ctypes.c_float * 4096
U64_2 = ctypes.c_uint64 * 2
U64_1 = ctypes.c_uint64 * 1
F32_1 = ctypes.c_float * 1

MANIFEST_ERR = {
    0: "OK",
    -1: "INVALID_N_ROWS_EDIT",
    -2: "EXCEEDS_MAX_EDIT_ROWS",
    -3: "INVALID_N_ROWS_TOTAL",
    -4: "INVALID_N_COLS",
    -5: "INVALID_ELEM_BYTES",
    -6: "INVALID_MAX_ROW_L2_PPM",
    -7: "INVALID_MAX_SUM_L2_PPM",
    -8: "INVALID_SLAB_CAP_BYTES",
    -9: "ROW_ID_OUT_OF_BOUNDS",
    -10: "ROW_IDS_NOT_STRICTLY_ASCENDING_UNIQUE",
    -11: "ROW_L2_EXCEEDS_BUDGET",
    -12: "SUM_L2_EXCEEDS_BUDGET",
    -13: "SLAB_CAPACITY_EXCEEDED",
}

GEOM_ERR = {
    0: "PASS",
    1: "SOLVER_CONDITION_FAILED",
    2: "MARGIN_RANGE_INVALID",
    3: "INVALID_MIN_GAIN",
    4: "INVALID_MIN_AFTER_POS",
    5: "TARGET_MARGIN_AFTER_TOO_LOW",
    6: "TARGET_MARGIN_GAIN_TOO_SMALL",
    7: "RETAIN_DRIFT_EXCEEDS_CAP",
    8: "REL_WEIGHT_NORM_EXCEEDS_CAP",
}

PROMO_ERR = {
    0: "PROMOTE",
    1: "PROVENANCE_MISMATCH",
    2: "REVERT_NOT_BIT_EXACT",
    3: "W8A16_QUANT_FAILED",
    4: "REPLAY_NOT_VERIFIED",
    5: "EMPTY_EVAL_SUITE",
    6: "EVAL_COUNT_EXCEEDS_TOTAL",
    7: "SEEN_TARGET_DID_NOT_IMPROVE",
    8: "UNSEEN_PARAPHRASE_DID_NOT_IMPROVE",
    9: "CONTROL_REGRESSION_DETECTED",
    10: "NLL_RANGE_INVALID",
    11: "HELDOUT_NLL_REGRESSION_EXCEEDS_CAP",
}

DRIFT_CODE = {
    0: "RAW_DELTA_SAFE",
    1: "RECOMPUTE_RECIPE_REQUIRED",
    2: "REJECT_STEP_ORDER",
    3: "REJECT_SHAPE_MISMATCH",
    4: "REJECT_INVALID_COSINE",
}

COMPOSE_ERR = {
    0: "PASS",
    -1: "INVALID_K_EDITS",
    -2: "INVALID_CAP_NORM_PPM",
    -3: "INVALID_CAP_DRIFT_PPM",
    -4: "CUMULATIVE_NORM_BUDGET_EXCEEDED",
    -5: "CUMULATIVE_DRIFT_BUDGET_EXCEEDED",
}


class RattleWeightDiffLib:
    def __init__(self, so_path: Path = DEFAULT_SO_PATH, receipt_path: Path = DEFAULT_RECEIPT_PATH):
        self.so_path = Path(so_path)
        self.receipt_path = Path(receipt_path)
        self.so_bytes = self.so_path.read_bytes()
        self.so_sha256 = hashlib.sha256(self.so_bytes).hexdigest()
        self.receipt = json.loads(self.receipt_path.read_text(encoding="utf-8"))
        self.receipt_sha_match = (self.receipt.get("proved_so_sha256") == self.so_sha256)
        lib = ctypes.CDLL(str(self.so_path))
        self.lib = lib

        lib.rattle_wdiff_validate_manifest.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.rattle_wdiff_validate_manifest.restype = ctypes.c_int64

        lib.rattle_wdiff_exact_inverse_law.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
        lib.rattle_wdiff_exact_inverse_law.restype = ctypes.c_uint64

        lib.rattle_wdiff_apply_q16_chunk.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.rattle_wdiff_apply_q16_chunk.restype = ctypes.c_int64

        lib.rattle_wdiff_revert_verify_q16_chunk.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.rattle_wdiff_revert_verify_q16_chunk.restype = ctypes.c_int64

        lib.rattle_wdiff_fp32_diff_and_bounds.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint64, ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.rattle_wdiff_fp32_diff_and_bounds.restype = ctypes.c_int64

        lib.rattle_wdiff_nullspace_geometry_gate.argtypes = [ctypes.c_uint64] * 9
        lib.rattle_wdiff_nullspace_geometry_gate.restype = ctypes.c_uint64

        lib.rattle_wdiff_promotion_gate.argtypes = [ctypes.c_uint64] * 16
        lib.rattle_wdiff_promotion_gate.restype = ctypes.c_uint64

        lib.rattle_wdiff_cross_ckpt_drift_gate.argtypes = [ctypes.c_uint64] * 9
        lib.rattle_wdiff_cross_ckpt_drift_gate.restype = ctypes.c_uint64

        lib.rattle_wdiff_compose_budgets_ppm.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.rattle_wdiff_compose_budgets_ppm.restype = ctypes.c_int64

    def validate_manifest(
        self,
        row_ids: list[int],
        row_l2_ppm: list[int],
        n_rows_total: int,
        n_cols: int,
        max_edit_rows: int,
        max_row_l2_ppm: int,
        max_sum_l2_ppm: int,
        slab_cap_bytes: int,
        elem_bytes: int,
    ) -> dict[str, Any]:
        n = len(row_ids)
        if n != len(row_l2_ppm):
            raise PublicError("row_ids and row_l2_ppm must have the same length")
        if n > 256:
            raise PublicError("At most 256 edited rows supported per manifest")
        r_arr = U64_256()
        l_arr = U64_256()
        for i in range(n):
            if row_ids[i] < 0 or row_l2_ppm[i] < 0:
                raise PublicError("row_ids and row_l2_ppm must be non-negative integers")
            r_arr[i] = int(row_ids[i])
            l_arr[i] = int(row_l2_ppm[i])
        out_off = U64_256()
        out_stats = U64_2()
        rc = int(self.lib.rattle_wdiff_validate_manifest(
            r_arr, l_arr, n, n_rows_total, n_cols, max_edit_rows,
            max_row_l2_ppm, max_sum_l2_ppm, slab_cap_bytes, elem_bytes,
            out_off, out_stats,
        ))
        return {
            "rc": rc,
            "ok": rc == 0,
            "code": MANIFEST_ERR.get(rc, f"ERR_{rc}"),
            "total_slab_bytes": int(out_stats[0]) if rc == 0 else None,
            "sum_l2_ppm": int(out_stats[1]) if rc == 0 else None,
            "offsets": [int(out_off[i]) for i in range(n)] if rc == 0 else [],
        }

    def q16_roundtrip_vectors(
        self,
        w_base: np.ndarray,
        delta: np.ndarray,
        q16_scale: int = 32768,
        max_abs_delta_q16: int = Q16_HALF,
    ) -> dict[str, Any]:
        w_flat = np.asarray(w_base, dtype=np.float64).ravel()
        d_flat = np.asarray(delta, dtype=np.float64).ravel()
        if w_flat.size != d_flat.size or w_flat.size == 0:
            raise PublicError("w_base and delta must be non-empty and same size")
        if not (np.all(np.isfinite(w_flat)) and np.all(np.isfinite(d_flat))):
            raise PublicError("Non-finite values in w_base or delta")
        total = int(w_flat.size)
        total_mismatches = 0
        max_q_err = 0.0
        chunks = 0
        for start in range(0, total, 4096):
            end = min(start + 4096, total)
            m = end - start
            wb_c = U64_4096()
            dm_c = U64_4096()
            dn_c = U8_4096()
            wp_c = U64_4096()
            wr_c = U64_4096()
            mm_c = U64_1()
            ws = np.rint(w_flat[start:end] * q16_scale).astype(np.int64)
            ds = np.rint(d_flat[start:end] * q16_scale).astype(np.int64)
            err = float(np.max(np.abs((ds / float(q16_scale)) - d_flat[start:end])))
            if err > max_q_err:
                max_q_err = err
            if int(np.min(ws)) < -Q16_HALF or int(np.max(ws)) > Q16_HALF:
                raise PublicError("Quantized weight out of safe Q16 domain [-2^29, 2^29]")
            if int(np.max(np.abs(ds))) > Q16_HALF:
                raise PublicError("Quantized delta out of safe Q16 domain [-2^29, 2^29]")
            for i in range(m):
                wb_c[i] = int(ws[i]) + Q16_OFFSET
                dv = int(ds[i])
                if dv < 0:
                    dm_c[i] = -dv
                    dn_c[i] = 1
                else:
                    dm_c[i] = dv
                    dn_c[i] = 0
            rc_app = int(self.lib.rattle_wdiff_apply_q16_chunk(wb_c, dm_c, dn_c, m, max_abs_delta_q16, wp_c))
            if rc_app != 0:
                return {"ok": False, "stage": "apply_q16", "rc": rc_app, "mismatches": -1}
            rc_rev = int(self.lib.rattle_wdiff_revert_verify_q16_chunk(wp_c, wb_c, dm_c, dn_c, m, wr_c, mm_c))
            total_mismatches += int(mm_c[0])
            chunks += 1
            if rc_rev != 0:
                return {"ok": False, "stage": "revert_verify_q16", "rc": rc_rev, "mismatches": total_mismatches}
        return {
            "ok": total_mismatches == 0,
            "exact_revert": total_mismatches == 0,
            "elements": total,
            "chunks": chunks,
            "mismatches": total_mismatches,
            "q16_scale": int(q16_scale),
            "max_q16_quant_err": round(max_q_err, 9),
        }

    def fp32_diff_and_bounds(self, w_post: np.ndarray, w_base: np.ndarray, max_abs_cap: float) -> dict[str, Any]:
        wp = np.asarray(w_post, dtype=np.float32).ravel()
        wb = np.asarray(w_base, dtype=np.float32).ravel()
        if wp.size != wb.size or wp.size == 0:
            raise PublicError("w_post and w_base must be non-empty and same size")
        max_seen = 0.0
        for start in range(0, int(wp.size), 4096):
            end = min(start + 4096, int(wp.size))
            m = end - start
            wp_c = F32_4096()
            wb_c = F32_4096()
            od_c = F32_4096()
            om_c = F32_1()
            for i in range(m):
                wp_c[i] = float(wp[start + i])
                wb_c[i] = float(wb[start + i])
            rc = int(self.lib.rattle_wdiff_fp32_diff_and_bounds(wp_c, wb_c, m, float(max_abs_cap), od_c, om_c))
            if rc != 0:
                return {"ok": False, "rc": rc, "max_abs_delta": None}
            if float(om_c[0]) > max_seen:
                max_seen = float(om_c[0])
        return {"ok": True, "rc": 0, "elements": int(wp.size), "max_abs_delta": round(max_seen, 8)}

    def nullspace_geometry_gate(
        self,
        margin_before_milli: int,
        margin_after_milli: int,
        min_gain_milli: int,
        min_after_pos_milli: int,
        retain_drift_ppm: int,
        max_retain_drift_ppm: int,
        rel_norm_ppm: int,
        max_rel_norm_ppm: int,
        solver_cond_ok: bool,
    ) -> dict[str, Any]:
        mb_u = int(margin_before_milli) + MARGIN_OFFSET
        ma_u = int(margin_after_milli) + MARGIN_OFFSET
        if mb_u < 0 or ma_u < 0:
            raise PublicError("margin_milli out of supported range [-1000000, +1000000]")
        rc = int(self.lib.rattle_wdiff_nullspace_geometry_gate(
            mb_u, ma_u, int(min_gain_milli), int(min_after_pos_milli),
            int(retain_drift_ppm), int(max_retain_drift_ppm),
            int(rel_norm_ppm), int(max_rel_norm_ppm),
            1 if solver_cond_ok else 0,
        ))
        return {"rc": rc, "ok": rc == 0, "code": GEOM_ERR.get(rc, f"ERR_{rc}")}

    def promotion_gate(
        self,
        provenance_ok: bool,
        revert_exact: bool,
        w8a16_ok: bool,
        replay_ok: bool,
        seen_before: int,
        seen_after: int,
        seen_total: int,
        unseen_before: int,
        unseen_after: int,
        unseen_total: int,
        ctrl_before: int,
        ctrl_after: int,
        ctrl_total: int,
        nll_before_milli: int,
        nll_after_milli: int,
        max_nll_reg_milli: int,
    ) -> dict[str, Any]:
        for name, v in (
            ("seen_before", seen_before), ("seen_after", seen_after), ("seen_total", seen_total),
            ("unseen_before", unseen_before), ("unseen_after", unseen_after), ("unseen_total", unseen_total),
            ("ctrl_before", ctrl_before), ("ctrl_after", ctrl_after), ("ctrl_total", ctrl_total),
            ("nll_before_milli", nll_before_milli), ("nll_after_milli", nll_after_milli), ("max_nll_reg_milli", max_nll_reg_milli),
        ):
            if v < 0:
                raise PublicError(f"{name} must be non-negative")
        rc = int(self.lib.rattle_wdiff_promotion_gate(
            1 if provenance_ok else 0,
            1 if revert_exact else 0,
            1 if w8a16_ok else 0,
            1 if replay_ok else 0,
            int(seen_before), int(seen_after), int(seen_total),
            int(unseen_before), int(unseen_after), int(unseen_total),
            int(ctrl_before), int(ctrl_after), int(ctrl_total),
            int(nll_before_milli), int(nll_after_milli), int(max_nll_reg_milli),
        ))
        return {"rc": rc, "ok": rc == 0, "verdict": "PROMOTE" if rc == 0 else "REJECT", "code": PROMO_ERR.get(rc, f"ERR_{rc}")}

    def cross_ckpt_drift_gate(
        self,
        step_a: int,
        step_b: int,
        shape_match: bool,
        base_drift_ppm: int,
        max_raw_drift_ppm: int,
        basis_cos_milli: int,
        min_basis_cos_milli: int,
        raw_ctrl_regressions: int,
        raw_target_ok: bool,
    ) -> dict[str, Any]:
        for name, v in (
            ("step_a", step_a), ("step_b", step_b), ("base_drift_ppm", base_drift_ppm),
            ("max_raw_drift_ppm", max_raw_drift_ppm), ("basis_cos_milli", basis_cos_milli),
            ("min_basis_cos_milli", min_basis_cos_milli), ("raw_ctrl_regressions", raw_ctrl_regressions),
        ):
            if v < 0:
                raise PublicError(f"{name} must be non-negative")
        rc = int(self.lib.rattle_wdiff_cross_ckpt_drift_gate(
            int(step_a), int(step_b), 1 if shape_match else 0,
            int(base_drift_ppm), int(max_raw_drift_ppm),
            int(basis_cos_milli), int(min_basis_cos_milli),
            int(raw_ctrl_regressions), 1 if raw_target_ok else 0,
        ))
        return {"rc": rc, "decision": DRIFT_CODE.get(rc, f"ERR_{rc}"), "raw_delta_safe": rc == 0, "recompute_required": rc == 1}

    def compose_budgets_ppm(
        self,
        norm_ppms: list[int],
        drift_ppms: list[int],
        cap_norm_ppm: int,
        cap_drift_ppm: int,
    ) -> dict[str, Any]:
        k = len(norm_ppms)
        if k != len(drift_ppms) or not (1 <= k <= 64):
            raise PublicError("norm_ppms and drift_ppms must have equal length in 1..64")
        na = U64_64()
        da = U64_64()
        for i in range(k):
            if norm_ppms[i] < 0 or drift_ppms[i] < 0:
                raise PublicError("budget ppm entries must be non-negative")
            na[i] = int(norm_ppms[i])
            da[i] = int(drift_ppms[i])
        out = U64_2()
        rc = int(self.lib.rattle_wdiff_compose_budgets_ppm(na, da, k, int(cap_norm_ppm), int(cap_drift_ppm), out))
        return {
            "rc": rc,
            "ok": rc == 0,
            "code": COMPOSE_ERR.get(rc, f"ERR_{rc}"),
            "total_norm_ppm": int(out[0]) if rc == 0 else None,
            "total_drift_ppm": int(out[1]) if rc == 0 else None,
        }


_LIB_LOCK = threading.Lock()
_LIB_SINGLETON: RattleWeightDiffLib | None = None


def get_rattle() -> RattleWeightDiffLib:
    global _LIB_SINGLETON
    with _LIB_LOCK:
        if _LIB_SINGLETON is None:
            _LIB_SINGLETON = RattleWeightDiffLib()
        return _LIB_SINGLETON


# =============================================================================
# TOOL HANDLERS
# =============================================================================

def _int_req(a: dict, k: str) -> int:
    v = a.get(k)
    if type(v) is not int:
        raise PublicError(f"{k} must be an integer")
    return v


def _bool_req(a: dict, k: str) -> bool:
    v = a.get(k)
    if type(v) is not bool:
        raise PublicError(f"{k} must be a boolean")
    return v


def handle_status(args: dict) -> dict[str, Any]:
    if args:
        raise PublicError("weight_diff_status takes no arguments")
    rt = get_rattle()
    # Live self-test of formally proved group-inverse law on positive & negative deltas
    rc_pos = int(rt.lib.rattle_wdiff_exact_inverse_law(Q16_OFFSET + 123456, 78901, 0))
    rc_neg = int(rt.lib.rattle_wdiff_exact_inverse_law(Q16_OFFSET - 123456, 78901, 1))
    rc_oob = int(rt.lib.rattle_wdiff_exact_inverse_law(Q16_OFFSET + Q16_HALF + 1, 1, 0))
    selftest_ok = (rc_pos == 0 and rc_neg == 0 and rc_oob == 1)
    return {
        "service": SERVER_NAME,
        "version": SERVER_VERSION,
        "crate": rt.receipt.get("crate"),
        "proved_so_path": str(rt.so_path),
        "proved_so_sha256": rt.so_sha256,
        "receipt_sha_match": rt.receipt_sha_match,
        "obligations_proved": rt.receipt.get("obligations_proved"),
        "user_axioms": rt.receipt.get("user_axioms"),
        "unproved_flag_used": rt.receipt.get("unproved_flag_used"),
        "fallback_used": rt.receipt.get("fallback_used"),
        "negative_mutants_rejected": f"{rt.receipt.get('negative_mutants_rejected')}/{rt.receipt.get('negative_mutants_total')}",
        "exports": rt.receipt.get("exports", []),
        "live_selftest_ok": selftest_ok,
    }


def handle_verify(args: dict) -> dict[str, Any]:
    rt = get_rattle()
    row_ids = args.get("row_ids")
    row_l2_ppm = args.get("row_l2_ppm")
    if not isinstance(row_ids, list) or not isinstance(row_l2_ppm, list) or not row_ids:
        raise PublicError("row_ids and row_l2_ppm must be non-empty integer lists")
    if not all(type(x) is int for x in row_ids) or not all(type(x) is int for x in row_l2_ppm):
        raise PublicError("row_ids and row_l2_ppm elements must be integers")

    manifest_res = rt.validate_manifest(
        row_ids=row_ids,
        row_l2_ppm=row_l2_ppm,
        n_rows_total=_int_req(args, "n_rows_total"),
        n_cols=_int_req(args, "n_cols"),
        max_edit_rows=int(args.get("max_edit_rows", 64)),
        max_row_l2_ppm=int(args.get("max_row_l2_ppm", 500000)),
        max_sum_l2_ppm=int(args.get("max_sum_l2_ppm", 2000000)),
        slab_cap_bytes=int(args.get("slab_cap_bytes", 16777216)),
        elem_bytes=int(args.get("elem_bytes", 2)),
    )

    q16_res = None
    fp32_res = None
    revert_exact = _bool_req(args, "revert_exact")
    if "sample_w_base" in args and "sample_delta" in args:
        w_b = np.asarray(args["sample_w_base"], dtype=np.float64)
        d_s = np.asarray(args["sample_delta"], dtype=np.float64)
        if w_b.size > 16384:
            raise PublicError("sample_w_base exceeds 16384-element limit")
        q16_res = rt.q16_roundtrip_vectors(w_b, d_s, q16_scale=int(args.get("q16_scale", 32768)))
        fp32_res = rt.fp32_diff_and_bounds(
            (w_b + d_s).astype(np.float32),
            w_b.astype(np.float32),
            max_abs_cap=float(args.get("max_abs_delta_cap", 2.0)),
        )
        # Override revert_exact with actual C-ABI measured roundtrip result!
        revert_exact = bool(revert_exact and q16_res["ok"] and fp32_res["ok"])

    geom_res = None
    if "geometry" in args and args["geometry"] is not None:
        g = args["geometry"]
        if not isinstance(g, dict):
            raise PublicError("geometry must be an object")
        geom_res = rt.nullspace_geometry_gate(
            margin_before_milli=_int_req(g, "margin_before_milli"),
            margin_after_milli=_int_req(g, "margin_after_milli"),
            min_gain_milli=int(g.get("min_gain_milli", 500)),
            min_after_pos_milli=int(g.get("min_after_pos_milli", 200)),
            retain_drift_ppm=_int_req(g, "retain_drift_ppm"),
            max_retain_drift_ppm=int(g.get("max_retain_drift_ppm", 50000)),
            rel_norm_ppm=_int_req(g, "rel_norm_ppm"),
            max_rel_norm_ppm=int(g.get("max_rel_norm_ppm", 500000)),
            solver_cond_ok=_bool_req(g, "solver_cond_ok"),
        )

    promo_res = rt.promotion_gate(
        provenance_ok=_bool_req(args, "provenance_ok"),
        revert_exact=revert_exact,
        w8a16_ok=_bool_req(args, "w8a16_ok"),
        replay_ok=_bool_req(args, "replay_ok"),
        seen_before=_int_req(args, "seen_before"),
        seen_after=_int_req(args, "seen_after"),
        seen_total=_int_req(args, "seen_total"),
        unseen_before=_int_req(args, "unseen_before"),
        unseen_after=_int_req(args, "unseen_after"),
        unseen_total=_int_req(args, "unseen_total"),
        ctrl_before=_int_req(args, "ctrl_before"),
        ctrl_after=_int_req(args, "ctrl_after"),
        ctrl_total=_int_req(args, "ctrl_total"),
        nll_before_milli=_int_req(args, "nll_before_milli"),
        nll_after_milli=_int_req(args, "nll_after_milli"),
        max_nll_reg_milli=int(args.get("max_nll_reg_milli", 10)),
    )

    all_ok = (
        manifest_res["ok"]
        and promo_res["ok"]
        and (geom_res is None or geom_res["ok"])
        and (q16_res is None or q16_res["ok"])
        and (fp32_res is None or fp32_res["ok"])
    )
    verdict = "PROMOTE" if all_ok else "REJECT"
    attestation_payload = {
        "proved_so_sha256": rt.so_sha256,
        "base_ckpt_sha256": str(args.get("base_ckpt_sha256", "")),
        "delta_sha256": str(args.get("delta_sha256", "")),
        "row_ids": row_ids,
        "verdict": verdict,
        "manifest_rc": manifest_res["rc"],
        "geometry_rc": geom_res["rc"] if geom_res else None,
        "promotion_rc": promo_res["rc"],
    }
    verdict_sha = hashlib.sha256(json.dumps(attestation_payload, sort_keys=True).encode()).hexdigest()

    return {
        "verdict": verdict,
        "all_gates_passed": all_ok,
        "verdict_sha256": verdict_sha,
        "proved_so_sha256": rt.so_sha256,
        "manifest_gate": manifest_res,
        "q16_roundtrip_gate": q16_res,
        "fp32_bounds_gate": fp32_res,
        "geometry_gate": geom_res,
        "promotion_gate": promo_res,
    }


def handle_solve_preview(args: dict) -> dict[str, Any]:
    rt = get_rattle()
    row_ids = args.get("row_ids")
    W_rows = np.asarray(args.get("W_rows"), dtype=np.float64)
    H_target = np.asarray(args.get("H_target"), dtype=np.float64)
    Y_delta = np.asarray(args.get("Y_delta"), dtype=np.float64)

    if not isinstance(row_ids, list) or not row_ids or not all(type(x) is int for x in row_ids):
        raise PublicError("row_ids must be a non-empty list of integers")
    if W_rows.ndim != 2 or H_target.ndim != 2 or Y_delta.ndim != 2:
        raise PublicError("W_rows, H_target, and Y_delta must be 2D numeric arrays")
    n_edit, D = W_rows.shape
    n_T, D_t = H_target.shape
    if n_edit != len(row_ids) or D != D_t or Y_delta.shape != (n_T, n_edit):
        raise PublicError("Shape mismatch among row_ids, W_rows [n_edit, D], H_target [n_T, D], and Y_delta [n_T, n_edit]")
    if not (1 <= n_edit <= 16 and 1 <= D <= 1024 and 1 <= n_T <= 64):
        raise PublicError("Dimensions out of preview limits (n_edit<=16, D<=1024, n_T<=64)")
    if not (np.all(np.isfinite(W_rows)) and np.all(np.isfinite(H_target)) and np.all(np.isfinite(Y_delta))):
        raise PublicError("Non-finite values in W_rows, H_target, or Y_delta")

    lam_retain = float(args.get("lam_retain", 300.0))
    lam_ridge = float(args.get("lam_ridge", 1.0))
    if not (math.isfinite(lam_retain) and lam_retain >= 0.0 and math.isfinite(lam_ridge) and lam_ridge > 0.0):
        raise PublicError("lam_retain must be >= 0 and lam_ridge must be > 0")

    H_retain_raw = args.get("H_retain")
    if H_retain_raw is not None:
        H_retain = np.asarray(H_retain_raw, dtype=np.float64)
        if H_retain.ndim != 2 or H_retain.shape[1] != D or not (1 <= H_retain.shape[0] <= 256):
            raise PublicError("H_retain must be [1..256, D]")
        if not np.all(np.isfinite(H_retain)):
            raise PublicError("Non-finite values in H_retain")
        C_R = (H_retain.T @ H_retain) / float(H_retain.shape[0])
    else:
        H_retain = None
        C_R = np.zeros((D, D), dtype=np.float64)

    # Exact closed-form preservation-constrained minimal-norm ridge solution:
    #   Delta = (H_T^T H_T + lam_retain * C_R + lam_ridge * I)^{-1} H_T^T Y_delta
    A = (H_target.T @ H_target) + lam_retain * C_R + lam_ridge * np.eye(D, dtype=np.float64)
    cond_num = float(np.linalg.cond(A))
    Delta_T = np.linalg.solve(A, H_target.T @ Y_delta)  # [D, n_edit]
    D_edit = Delta_T.T.astype(np.float32)               # [n_edit, D]
    W_base_f32 = W_rows.astype(np.float32)
    W_post_f32 = (W_base_f32 + D_edit).astype(np.float32)

    # Target shift accuracy & retention orthogonality diagnostics
    achieved_T = H_target @ D_edit.T
    target_residual_rms = float(np.sqrt(np.mean((achieved_T - Y_delta) ** 2)))
    if H_retain is not None:
        base_ret = H_retain @ W_base_f32.T
        delta_ret = H_retain @ D_edit.T
        retain_drift_rms = float(np.linalg.norm(delta_ret) / (np.linalg.norm(base_ret) + 1e-12))
    else:
        retain_drift_rms = 0.0

    row_l2_ppm = [
        int(round(1e6 * float(np.linalg.norm(D_edit[i])) / (float(np.linalg.norm(W_base_f32[i])) + 1e-12)))
        for i in range(n_edit)
    ]
    rel_norm_ppm = int(round(1e6 * float(np.linalg.norm(D_edit)) / (float(np.linalg.norm(W_base_f32)) + 1e-12)))

    # Simulated per-row W8A16 quantization error on W_post
    maxabs = np.maximum(np.max(np.abs(W_post_f32), axis=1, keepdims=True), 1e-8)
    scale = maxabs / 127.0
    W_w8 = (np.clip(np.rint(W_post_f32 / scale), -127.0, 127.0) * scale).astype(np.float32)
    w8_target_shift = H_target @ (W_w8 - W_base_f32).T
    w8_shift_max_err = float(np.max(np.abs(w8_target_shift - achieved_T)))

    # Run Rattle-proved C-ABI checks directly on the solved diff!
    manifest_res = rt.validate_manifest(
        row_ids=row_ids,
        row_l2_ppm=row_l2_ppm,
        n_rows_total=int(args.get("n_rows_total", max(row_ids) + 1)),
        n_cols=D,
        max_edit_rows=int(args.get("max_edit_rows", 64)),
        max_row_l2_ppm=int(args.get("max_row_l2_ppm", 500000)),
        max_sum_l2_ppm=int(args.get("max_sum_l2_ppm", 2000000)),
        slab_cap_bytes=int(args.get("slab_cap_bytes", 16777216)),
        elem_bytes=int(args.get("elem_bytes", 2)),
    )
    q16_res = rt.q16_roundtrip_vectors(W_base_f32, D_edit, q16_scale=int(args.get("q16_scale", 32768)))
    fp32_res = rt.fp32_diff_and_bounds(W_post_f32, W_base_f32, max_abs_cap=float(args.get("max_abs_delta_cap", 2.0)))

    delta_sha = hashlib.sha256(np.ascontiguousarray(D_edit).tobytes()).hexdigest()
    base_sha = hashlib.sha256(np.ascontiguousarray(W_base_f32).tobytes()).hexdigest()

    out: dict[str, Any] = {
        "row_ids": row_ids,
        "shape": [n_edit, D],
        "lam_retain": lam_retain,
        "lam_ridge": lam_ridge,
        "cond_num": round(cond_num, 3),
        "solver_cond_ok": bool(math.isfinite(cond_num) and cond_num < 1e9),
        "base_rows_sha256": base_sha,
        "delta_sha256": delta_sha,
        "row_l2_ppm": row_l2_ppm,
        "rel_weight_norm_ppm": rel_norm_ppm,
        "retain_drift_ppm": int(round(1e6 * retain_drift_rms)),
        "target_residual_rms": round(target_residual_rms, 6),
        "achieved_target_mean": [round(float(x), 5) for x in np.mean(achieved_T, axis=0)],
        "w8a16_target_max_err": round(w8_shift_max_err, 6),
        "rattle_manifest_gate": manifest_res,
        "rattle_q16_roundtrip": q16_res,
        "rattle_fp32_bounds": fp32_res,
        "proved_so_sha256": rt.so_sha256,
    }
    if bool(args.get("return_deltas", False)):
        out["delta_rows"] = [[round(float(v), 7) for v in row] for row in D_edit]
    return out


def handle_replay_audit(args: dict) -> dict[str, Any]:
    rt = get_rattle()
    step_a = _int_req(args, "step_a")
    step_b = _int_req(args, "step_b")
    shape_match = _bool_req(args, "shape_match")

    # Optionally compute base_drift_ppm directly from W_a_rows & W_b_rows!
    if "W_a_rows" in args and "W_b_rows" in args:
        wa = np.asarray(args["W_a_rows"], dtype=np.float64)
        wb = np.asarray(args["W_b_rows"], dtype=np.float64)
        if wa.shape != wb.shape or wa.size == 0 or wa.size > 16384:
            raise PublicError("W_a_rows and W_b_rows must match in shape and have 1..16384 elements")
        if not (np.all(np.isfinite(wa)) and np.all(np.isfinite(wb))):
            raise PublicError("Non-finite values in W_a_rows or W_b_rows")
        base_drift_ppm = int(round(1e6 * float(np.linalg.norm(wb - wa) / (np.linalg.norm(wa) + 1e-12))))
    else:
        base_drift_ppm = _int_req(args, "base_drift_ppm")

    # Optionally compute basis_cos_milli directly from H_a_mean & H_b_mean!
    if "H_a_mean" in args and "H_b_mean" in args:
        ha = np.asarray(args["H_a_mean"], dtype=np.float64).ravel()
        hb = np.asarray(args["H_b_mean"], dtype=np.float64).ravel()
        if ha.shape != hb.shape or ha.size == 0 or ha.size > 4096:
            raise PublicError("H_a_mean and H_b_mean must match in shape and have 1..4096 elements")
        cos_val = float(np.dot(ha, hb) / (np.linalg.norm(ha) * np.linalg.norm(hb) + 1e-12))
        basis_cos_milli = int(round(1000.0 * max(0.0, min(1.0, cos_val))))
    else:
        basis_cos_milli = _int_req(args, "basis_cos_milli")

    drift_res = rt.cross_ckpt_drift_gate(
        step_a=step_a,
        step_b=step_b,
        shape_match=shape_match,
        base_drift_ppm=base_drift_ppm,
        max_raw_drift_ppm=int(args.get("max_raw_drift_ppm", 20000)),
        basis_cos_milli=basis_cos_milli,
        min_basis_cos_milli=int(args.get("min_basis_cos_milli", 980)),
        raw_ctrl_regressions=_int_req(args, "raw_ctrl_regressions"),
        raw_target_ok=_bool_req(args, "raw_target_ok"),
    )

    compose_res = None
    if "stack_norm_ppms" in args and "stack_drift_ppms" in args:
        sn = args["stack_norm_ppms"]
        sd = args["stack_drift_ppms"]
        if not isinstance(sn, list) or not isinstance(sd, list) or not all(type(x) is int for x in sn + sd):
            raise PublicError("stack_norm_ppms and stack_drift_ppms must be lists of integers")
        compose_res = rt.compose_budgets_ppm(
            norm_ppms=sn,
            drift_ppms=sd,
            cap_norm_ppm=int(args.get("cap_norm_ppm", 500000)),
            cap_drift_ppm=int(args.get("cap_drift_ppm", 100000)),
        )

    return {
        "step_a": step_a,
        "step_b": step_b,
        "step_delta": step_b - step_a,
        "computed_base_drift_ppm": base_drift_ppm,
        "computed_basis_cos_milli": basis_cos_milli,
        "drift_gate": drift_res,
        "compose_budget_gate": compose_res,
        "proved_so_sha256": rt.so_sha256,
    }


# =============================================================================
# MCP SCHEMA & JSON-RPC 2.0 TRANSPORT
# =============================================================================

def schema(name: str, description: str, props: dict, required: list[str]) -> dict:
    return dict(
        name=name,
        description=description,
        inputSchema=dict(
            type="object",
            properties=props,
            additionalProperties=False,
            required=required,
        ),
        annotations=dict(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )


TOOLS = [
    schema(
        TOOL_STATUS,
        "Return formal-proof attestation, runtime SHA-256 verification, negative-mutant count, and live self-test for the zero-axiom Rattle weight-edit diff library (`librattle_weight_diff_proved.so`).",
        {},
        [],
    ),
    schema(
        TOOL_VERIFY,
        "Run the formally proved Rattle C-ABI verification pipeline on a weight-edit diff manifest, optional Q16/FP32 weight vectors, nullspace preservation geometry, and end-to-end promotion criteria (seen+unseen target gain, zero control regressions, held-out NLL cap, W8A16 & replay).",
        dict(
            base_ckpt_sha256=dict(type="string", maxLength=128),
            delta_sha256=dict(type="string", maxLength=128),
            row_ids=dict(type="array", items=dict(type="integer", minimum=0), minItems=1, maxItems=256),
            row_l2_ppm=dict(type="array", items=dict(type="integer", minimum=0), minItems=1, maxItems=256),
            n_rows_total=dict(type="integer", minimum=1, maximum=1048576),
            n_cols=dict(type="integer", minimum=1, maximum=65536),
            max_edit_rows=dict(type="integer", minimum=1, maximum=256),
            max_row_l2_ppm=dict(type="integer", minimum=1, maximum=10000000),
            max_sum_l2_ppm=dict(type="integer", minimum=1, maximum=100000000),
            slab_cap_bytes=dict(type="integer", minimum=1, maximum=1073741824),
            elem_bytes=dict(type="integer", enum=[2, 4]),
            provenance_ok=dict(type="boolean"),
            revert_exact=dict(type="boolean"),
            w8a16_ok=dict(type="boolean"),
            replay_ok=dict(type="boolean"),
            seen_before=dict(type="integer", minimum=0),
            seen_after=dict(type="integer", minimum=0),
            seen_total=dict(type="integer", minimum=1),
            unseen_before=dict(type="integer", minimum=0),
            unseen_after=dict(type="integer", minimum=0),
            unseen_total=dict(type="integer", minimum=1),
            ctrl_before=dict(type="integer", minimum=0),
            ctrl_after=dict(type="integer", minimum=0),
            ctrl_total=dict(type="integer", minimum=1),
            nll_before_milli=dict(type="integer", minimum=0, maximum=1000000),
            nll_after_milli=dict(type="integer", minimum=0, maximum=1000000),
            max_nll_reg_milli=dict(type="integer", minimum=0, maximum=100000),
            sample_w_base=dict(type="array", items=dict(type="number"), maxItems=16384),
            sample_delta=dict(type="array", items=dict(type="number"), maxItems=16384),
            q16_scale=dict(type="integer", minimum=1, maximum=1048576),
            max_abs_delta_cap=dict(type="number", exclusiveMinimum=0),
            geometry=dict(
                type="object",
                additionalProperties=False,
                properties=dict(
                    margin_before_milli=dict(type="integer"),
                    margin_after_milli=dict(type="integer"),
                    min_gain_milli=dict(type="integer", minimum=1),
                    min_after_pos_milli=dict(type="integer", minimum=1),
                    retain_drift_ppm=dict(type="integer", minimum=0),
                    max_retain_drift_ppm=dict(type="integer", minimum=0),
                    rel_norm_ppm=dict(type="integer", minimum=0),
                    max_rel_norm_ppm=dict(type="integer", minimum=0),
                    solver_cond_ok=dict(type="boolean"),
                ),
                required=["margin_before_milli", "margin_after_milli", "retain_drift_ppm", "rel_norm_ppm", "solver_cond_ok"],
            ),
        ),
        [
            "row_ids", "row_l2_ppm", "n_rows_total", "n_cols",
            "provenance_ok", "revert_exact", "w8a16_ok", "replay_ok",
            "seen_before", "seen_after", "seen_total",
            "unseen_before", "unseen_after", "unseen_total",
            "ctrl_before", "ctrl_after", "ctrl_total",
            "nll_before_milli", "nll_after_milli",
        ],
    ),
    schema(
        TOOL_SOLVE,
        "Deterministically compute a closed-form covariance/nullspace-constrained minimal-norm sparse row delta `(H_T^T H_T + lam_retain * C_R + lam_ridge * I)^{-1} H_T^T Y_delta` and verify the resulting diff with the zero-axiom Rattle manifest, Q16 bit-exact apply/revert, and FP32 bounds kernels (pure math, zero live model writes).",
        dict(
            row_ids=dict(type="array", items=dict(type="integer", minimum=0), minItems=1, maxItems=16),
            W_rows=dict(type="array", items=dict(type="array", items=dict(type="number"))),
            H_target=dict(type="array", items=dict(type="array", items=dict(type="number"))),
            Y_delta=dict(type="array", items=dict(type="array", items=dict(type="number"))),
            H_retain=dict(type="array", items=dict(type="array", items=dict(type="number"))),
            lam_retain=dict(type="number", minimum=0),
            lam_ridge=dict(type="number", exclusiveMinimum=0),
            n_rows_total=dict(type="integer", minimum=1, maximum=1048576),
            max_edit_rows=dict(type="integer", minimum=1, maximum=256),
            max_row_l2_ppm=dict(type="integer", minimum=1, maximum=10000000),
            max_sum_l2_ppm=dict(type="integer", minimum=1, maximum=100000000),
            slab_cap_bytes=dict(type="integer", minimum=1, maximum=1073741824),
            elem_bytes=dict(type="integer", enum=[2, 4]),
            q16_scale=dict(type="integer", minimum=1, maximum=1048576),
            max_abs_delta_cap=dict(type="number", exclusiveMinimum=0),
            return_deltas=dict(type="boolean"),
        ),
        ["row_ids", "W_rows", "H_target", "Y_delta"],
    ),
    schema(
        TOOL_REPLAY,
        "Run the formally proved Rattle cross-checkpoint drift classifier (`RAW_DELTA_SAFE` vs `RECOMPUTE_RECIPE_REQUIRED` vs `REJECT`) across step_a -> step_b, plus optional triangle-inequality cumulative budget audit for stacked sequential weight edits.",
        dict(
            step_a=dict(type="integer", minimum=0),
            step_b=dict(type="integer", minimum=0),
            shape_match=dict(type="boolean"),
            base_drift_ppm=dict(type="integer", minimum=0),
            max_raw_drift_ppm=dict(type="integer", minimum=0),
            basis_cos_milli=dict(type="integer", minimum=0, maximum=1000),
            min_basis_cos_milli=dict(type="integer", minimum=0, maximum=1000),
            raw_ctrl_regressions=dict(type="integer", minimum=0),
            raw_target_ok=dict(type="boolean"),
            W_a_rows=dict(type="array", items=dict(type="array", items=dict(type="number"))),
            W_b_rows=dict(type="array", items=dict(type="array", items=dict(type="number"))),
            H_a_mean=dict(type="array", items=dict(type="number")),
            H_b_mean=dict(type="array", items=dict(type="number")),
            stack_norm_ppms=dict(type="array", items=dict(type="integer", minimum=0), minItems=1, maxItems=64),
            stack_drift_ppms=dict(type="array", items=dict(type="integer", minimum=0), minItems=1, maxItems=64),
            cap_norm_ppm=dict(type="integer", minimum=1, maximum=10000000),
            cap_drift_ppm=dict(type="integer", minimum=1, maximum=10000000),
        ),
        ["step_a", "step_b", "shape_match", "raw_ctrl_regressions", "raw_target_ok"],
    ),
]


def dispatch(name: Any, args: Any) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise PublicError("arguments must be an object")
    if name == TOOL_STATUS:
        return handle_status(args)
    if name == TOOL_VERIFY:
        return handle_verify(args)
    if name == TOOL_SOLVE:
        return handle_solve_preview(args)
    if name == TOOL_REPLAY:
        return handle_replay_audit(args)
    raise PublicError(f"Unknown tool: {name}")


def rpc(req: dict[str, Any]) -> dict[str, Any]:
    res: dict[str, Any] = dict(jsonrpc="2.0", id=req["id"])
    method = req["method"]
    p = req.get("params", {})
    if not isinstance(p, dict):
        res["error"] = dict(code=-32602, message="Invalid params")
        return res
    if method == "initialize":
        ver = p.get("protocolVersion")
        res["result"] = dict(
            protocolVersion=ver if ver in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25") else "2025-03-26",
            serverInfo=dict(name=SERVER_NAME, version=SERVER_VERSION),
            capabilities={"tools": {}},
        )
    elif method == "ping":
        res["result"] = {}
    elif method == "tools/list":
        res["result"] = {"tools": TOOLS}
    elif method == "tools/call":
        try:
            val = dict(ok=True, **dispatch(p.get("name"), p.get("arguments", {})))
        except PublicError as e:
            val = dict(ok=False, error=str(e))
        except Exception:
            val = dict(ok=False, error="Weight-diff verification engine internal error.")
        res["result"] = dict(
            content=[dict(type="text", text=json.dumps(val, separators=(",", ":")))],
            isError=not val["ok"],
        )
    else:
        res["error"] = dict(code=-32601, message="Unknown method")
    return res


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(8)

    def log_message(self, *args):
        pass

    def respond(self, status_code: int, payload: Any = None):
        data = b"" if payload is None else json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def do_POST(self):
        if self.client_address[0] not in PEERS or "Origin" in self.headers:
            return self.respond(403)
        if self.path != "/mcp":
            return self.respond(404)
        try:
            if len(self.headers.get_all("Content-Length", [])) != 1 or "Transfer-Encoding" in self.headers:
                return self.respond(400)
            n = int(self.headers["Content-Length"])
            if not 0 < n <= MAX_BODY_BYTES or self.headers.get_content_type() != "application/json":
                return self.respond(400)
            q = json.loads(self.rfile.read(n))
            if not isinstance(q, dict) or q.get("jsonrpc") != "2.0" or type(q.get("method")) is not str:
                return self.respond(400)
            if "id" not in q:
                return self.respond(202)
            if type(q["id"]) not in (type(None), int, str):
                return self.respond(400)
        except (ValueError, OSError, RecursionError):
            return self.respond(400)
        self.respond(200, rpc(q))


class Server(ThreadingHTTPServer):
    capacity = threading.BoundedSemaphore(4)

    def process_request(self, request, address):
        if address[0] not in PEERS or not self.capacity.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except Exception:
            self.capacity.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.capacity.release()

    def handle_error(self, request, address):
        pass


if __name__ == "__main__":
    # Eagerly verify proved .so loads cleanly before serving
    get_rattle()
    Server((HOST, PORT), Handler).serve_forever()
