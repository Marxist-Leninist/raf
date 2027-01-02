#!/usr/bin/env python3
# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for `rattle_binary_dory_driver` reference math and emitted PTX structure."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

from rattle_binary_dory_driver import (
    SM75_KERNELS,
    SM87_KERNELS,
    ref_binary_dory_elr,
    ref_bipolar_sign,
    ref_gdp_householder_step,
    ref_relu2,
    ref_soft_snr_step,
    ref_ste_clip,
    ref_symlog4_step,
)

HERE = Path(__file__).resolve().parent


class TestBinaryDoryDriver(unittest.TestCase):
    def test_ptx_entries_and_targets(self) -> None:
        sm75 = (HERE / "sm_75.ptx").read_text("utf-8")
        sm87 = (HERE / "sm_87.ptx").read_text("utf-8")
        self.assertIn(".target sm_75\n", sm75)
        self.assertIn(".target sm_87\n", sm87)
        self.assertNotIn("bf16", sm75)
        self.assertIn("cvt.rn.bf16x2.f32 ", sm87)
        for k in SM75_KERNELS:
            self.assertIn(f".visible .entry {k}(", sm75)
        for k in SM87_KERNELS:
            self.assertIn(f".visible .entry {k}(", sm87)

    def test_bipolar_and_relu2_and_ste(self) -> None:
        self.assertEqual(ref_bipolar_sign(0.0), 1.0)
        self.assertEqual(ref_bipolar_sign(0.25), 1.0)
        self.assertEqual(ref_bipolar_sign(-1e-6), -1.0)
        self.assertEqual(ref_bipolar_sign(float("nan")), -1.0)
        self.assertEqual(ref_relu2(-2.0), 0.0)
        self.assertEqual(ref_relu2(float("nan")), 0.0)
        self.assertAlmostEqual(ref_relu2(1.5), 2.25)
        self.assertEqual(ref_ste_clip(3.5, 0.5, 1.0), 3.5)
        self.assertEqual(ref_ste_clip(3.5, -1.0, 1.0), 3.5)
        self.assertEqual(ref_ste_clip(3.5, -1.01, 1.0), 0.0)

    def test_symlog4_and_soft_snr(self) -> None:
        for r in range(16):
            self.assertEqual(ref_symlog4_step(r, 1, 0), r)
            up = ref_symlog4_step(r, 1, 1)
            dn = ref_symlog4_step(r, 0, 1)
            self.assertTrue(0 <= up <= 15 and 0 <= dn <= 15)
            self.assertLessEqual(abs(up - r), 1)
            self.assertLessEqual(abs(dn - r), 1)
        # 1/K loop flip conservation reduces flip prob cleanly
        self.assertEqual(ref_soft_snr_step(7, -10.0, 0.05, 1.0, 0.5, 1.5, 0.2, 0.25, 0.5, 0.25), 7)
        self.assertEqual(ref_soft_snr_step(7, -10.0, 0.01, 1.0, 0.5, 1.5, 0.2, 0.25, 0.5, 0.25), 8)

    def test_elr_anchor_convex_envelope(self) -> None:
        vals = [1.0, 3.0, -2.0]
        lo, hi = min(vals), max(vals)
        for z in (-10.0, -1.0, 0.0, 1.0, 10.0, float("nan")):
            for g in (-0.5, 0.0, 0.2, 0.8, 1.5):
                y = ref_binary_dory_elr(vals[0], vals[1], vals[2], z, g, 0.06, 0.65)
                self.assertTrue(lo - 1e-6 <= y <= hi + 1e-6, (z, g, y))

    def test_gdp_householder_clamp(self) -> None:
        # beta > 2 is clamped to 2.0, alpha > 0.9999 clamped to 0.9999
        y = ref_gdp_householder_step(1.0, 1.0, 1.0, 0.0, 5.0, 5.0)
        self.assertAlmostEqual(y, -0.9999, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
