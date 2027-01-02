"""Unit and integration tests for sg-weight-edit-diff MCP server + Rattle C-ABI."""
from __future__ import annotations

import json
import unittest
import numpy as np

import wdiff_mcp as m


class WeightDiffMcpTests(unittest.TestCase):
    def _call(self, name: str, args: dict):
        resp = m.rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
        self.assertIn("result", resp)
        body = json.loads(resp["result"]["content"][0]["text"])
        return resp["result"]["isError"], body

    def test_01_tools_list_and_status(self):
        resp = m.rpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        names = [t["name"] for t in resp["result"]["tools"]]
        self.assertEqual(names, [m.TOOL_STATUS, m.TOOL_VERIFY, m.TOOL_SOLVE, m.TOOL_REPLAY])

        is_err, body = self._call(m.TOOL_STATUS, {})
        self.assertFalse(is_err)
        self.assertTrue(body["ok"])
        self.assertTrue(body["receipt_sha_match"])
        self.assertTrue(body["live_selftest_ok"])
        self.assertEqual(body["user_axioms"], 0)
        self.assertFalse(body["unproved_flag_used"])
        self.assertFalse(body["fallback_used"])
        self.assertEqual(body["negative_mutants_rejected"], "7/7")

    def test_02_verify_promote_happy_path(self):
        is_err, body = self._call(m.TOOL_VERIFY, {
            "base_ckpt_sha256": "abc123",
            "delta_sha256": "def456",
            "row_ids": [100, 200, 300],
            "row_l2_ppm": [12000, 8000, 5000],
            "n_rows_total": 128800,
            "n_cols": 1024,
            "provenance_ok": True,
            "revert_exact": True,
            "w8a16_ok": True,
            "replay_ok": True,
            "seen_before": 1, "seen_after": 8, "seen_total": 8,
            "unseen_before": 2, "unseen_after": 9, "unseen_total": 10,
            "ctrl_before": 14, "ctrl_after": 14, "ctrl_total": 16,
            "nll_before_milli": 3850, "nll_after_milli": 3851, "max_nll_reg_milli": 10,
            "sample_w_base": [0.125, -0.5, 0.75, -0.25],
            "sample_delta": [0.05, -0.025, 0.01, -0.03],
            "geometry": {
                "margin_before_milli": -1500,
                "margin_after_milli": 2200,
                "retain_drift_ppm": 1200,
                "rel_norm_ppm": 15000,
                "solver_cond_ok": True,
            },
        })
        self.assertFalse(is_err)
        self.assertEqual(body["verdict"], "PROMOTE")
        self.assertTrue(body["all_gates_passed"])
        self.assertTrue(body["q16_roundtrip_gate"]["exact_revert"])
        self.assertEqual(body["q16_roundtrip_gate"]["mismatches"], 0)
        self.assertEqual(body["manifest_gate"]["total_slab_bytes"], 3 * 1024 * 2)

    def test_03_verify_rejects_control_regression(self):
        is_err, body = self._call(m.TOOL_VERIFY, {
            "row_ids": [10, 20],
            "row_l2_ppm": [5000, 5000],
            "n_rows_total": 128800,
            "n_cols": 1024,
            "provenance_ok": True,
            "revert_exact": True,
            "w8a16_ok": True,
            "replay_ok": True,
            "seen_before": 1, "seen_after": 8, "seen_total": 8,
            "unseen_before": 2, "unseen_after": 9, "unseen_total": 10,
            "ctrl_before": 14, "ctrl_after": 13, "ctrl_total": 16,  # REGRESSION!
            "nll_before_milli": 3850, "nll_after_milli": 3850,
        })
        self.assertFalse(is_err)
        self.assertEqual(body["verdict"], "REJECT")
        self.assertEqual(body["promotion_gate"]["code"], "CONTROL_REGRESSION_DETECTED")

    def test_04_verify_rejects_duplicate_unsorted_rows(self):
        is_err, body = self._call(m.TOOL_VERIFY, {
            "row_ids": [20, 20],  # DUPLICATE!
            "row_l2_ppm": [5000, 5000],
            "n_rows_total": 128800,
            "n_cols": 1024,
            "provenance_ok": True, "revert_exact": True, "w8a16_ok": True, "replay_ok": True,
            "seen_before": 1, "seen_after": 8, "seen_total": 8,
            "unseen_before": 2, "unseen_after": 9, "unseen_total": 10,
            "ctrl_before": 14, "ctrl_after": 14, "ctrl_total": 16,
            "nll_before_milli": 3850, "nll_after_milli": 3850,
        })
        self.assertFalse(is_err)
        self.assertEqual(body["verdict"], "REJECT")
        self.assertEqual(body["manifest_gate"]["code"], "ROW_IDS_NOT_STRICTLY_ASCENDING_UNIQUE")

    def test_05_verify_rejects_unseen_paraphrase_failure(self):
        is_err, body = self._call(m.TOOL_VERIFY, {
            "row_ids": [10, 20],
            "row_l2_ppm": [5000, 5000],
            "n_rows_total": 128800,
            "n_cols": 1024,
            "provenance_ok": True, "revert_exact": True, "w8a16_ok": True, "replay_ok": True,
            "seen_before": 1, "seen_after": 8, "seen_total": 8,
            "unseen_before": 2, "unseen_after": 2, "unseen_total": 10,  # NO UNSEEN GAIN!
            "ctrl_before": 14, "ctrl_after": 14, "ctrl_total": 16,
            "nll_before_milli": 3850, "nll_after_milli": 3850,
        })
        self.assertFalse(is_err)
        self.assertEqual(body["verdict"], "REJECT")
        self.assertEqual(body["promotion_gate"]["code"], "UNSEEN_PARAPHRASE_DID_NOT_IMPROVE")

    def test_06_solve_preview_orthogonality_and_q16_roundtrip(self):
        rng = np.random.default_rng(42)
        D = 32
        # Construct orthogonal target vs retention subspaces
        H_target = np.zeros((4, D))
        H_target[:, :4] = rng.normal(size=(4, 4)) + np.eye(4) * 2.0
        H_retain = np.zeros((16, D))
        H_retain[:, 4:] = rng.normal(size=(16, D - 4))
        W_rows = rng.normal(scale=1.0, size=(2, D))
        Y_delta = np.array([[1.2, -0.9]] * 4)

        is_err, body = self._call(m.TOOL_SOLVE, {
            "row_ids": [42, 99],
            "W_rows": W_rows.tolist(),
            "H_target": H_target.tolist(),
            "Y_delta": Y_delta.tolist(),
            "H_retain": H_retain.tolist(),
            "lam_retain": 500.0,
            "lam_ridge": 0.5,
            "n_rows_total": 128800,
            "max_row_l2_ppm": 500000,
            "max_sum_l2_ppm": 1000000,
            "max_abs_delta_cap": 2.0,
            "return_deltas": True,
        })
        self.assertFalse(is_err)
        self.assertTrue(body["ok"])
        self.assertTrue(body["solver_cond_ok"])
        self.assertTrue(body["rattle_manifest_gate"]["ok"], body["rattle_manifest_gate"])
        self.assertTrue(body["rattle_q16_roundtrip"]["exact_revert"])
        self.assertEqual(body["rattle_q16_roundtrip"]["mismatches"], 0)
        self.assertTrue(body["rattle_fp32_bounds"]["ok"])
        # Because H_retain is orthogonal to H_target, retention drift must be virtually 0!
        self.assertLess(body["retain_drift_ppm"], 100)
        self.assertEqual(len(body["delta_rows"]), 2)

        # Also verify tight budget rejection via Rattle manifest gate
        is_err2, body2 = self._call(m.TOOL_SOLVE, {
            "row_ids": [42, 99],
            "W_rows": W_rows.tolist(),
            "H_target": H_target.tolist(),
            "Y_delta": Y_delta.tolist(),
            "H_retain": H_retain.tolist(),
            "lam_retain": 500.0,
            "lam_ridge": 0.5,
            "n_rows_total": 128800,
            "max_row_l2_ppm": 1000,  # 0.1% cap -> must reject!
            "max_sum_l2_ppm": 1000000,
        })
        self.assertFalse(is_err2)
        self.assertFalse(body2["rattle_manifest_gate"]["ok"])
        self.assertEqual(body2["rattle_manifest_gate"]["code"], "ROW_L2_EXCEEDS_BUDGET")

    def test_07_replay_audit_raw_safe_vs_recompute_vs_reject(self):
        # Case A: close checkpoint -> RAW_DELTA_SAFE
        is_err, b1 = self._call(m.TOOL_REPLAY, {
            "step_a": 30100, "step_b": 30400, "shape_match": True,
            "base_drift_ppm": 5000, "max_raw_drift_ppm": 20000,
            "basis_cos_milli": 995, "min_basis_cos_milli": 980,
            "raw_ctrl_regressions": 0, "raw_target_ok": True,
            "stack_norm_ppms": [12000, 15000, 8000],
            "stack_drift_ppms": [1500, 2000, 1000],
        })
        self.assertFalse(is_err)
        self.assertEqual(b1["drift_gate"]["decision"], "RAW_DELTA_SAFE")
        self.assertTrue(b1["compose_budget_gate"]["ok"])
        self.assertEqual(b1["compose_budget_gate"]["total_norm_ppm"], 35000)

        # Case B: drifted checkpoint -> RECOMPUTE_RECIPE_REQUIRED
        is_err, b2 = self._call(m.TOOL_REPLAY, {
            "step_a": 30100, "step_b": 35000, "shape_match": True,
            "base_drift_ppm": 85000, "max_raw_drift_ppm": 20000,
            "basis_cos_milli": 910, "min_basis_cos_milli": 980,
            "raw_ctrl_regressions": 0, "raw_target_ok": True,
        })
        self.assertFalse(is_err)
        self.assertEqual(b2["drift_gate"]["decision"], "RECOMPUTE_RECIPE_REQUIRED")

        # Case C: backwards step order -> REJECT_STEP_ORDER
        is_err, b3 = self._call(m.TOOL_REPLAY, {
            "step_a": 30100, "step_b": 16500, "shape_match": True,
            "base_drift_ppm": 1000, "basis_cos_milli": 999,
            "raw_ctrl_regressions": 0, "raw_target_ok": True,
        })
        self.assertFalse(is_err)
        self.assertEqual(b3["drift_gate"]["decision"], "REJECT_STEP_ORDER")

        # Case D: stacked multi-edit budget exceeded
        is_err, b4 = self._call(m.TOOL_REPLAY, {
            "step_a": 30100, "step_b": 30400, "shape_match": True,
            "base_drift_ppm": 5000, "basis_cos_milli": 995,
            "raw_ctrl_regressions": 0, "raw_target_ok": True,
            "stack_norm_ppms": [300000, 300000],
            "stack_drift_ppms": [1000, 1000],
            "cap_norm_ppm": 500000,
        })
        self.assertFalse(is_err)
        self.assertFalse(b4["compose_budget_gate"]["ok"])
        self.assertEqual(b4["compose_budget_gate"]["code"], "CUMULATIVE_NORM_BUDGET_EXCEEDED")


if __name__ == "__main__":
    unittest.main()
