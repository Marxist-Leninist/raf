#!/usr/bin/env python3
# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification of `python_proved_binary_dory`:
1. Verifies PEP 427 wheel RECORD SHA-256 digests and A1 proof metadata.
2. Installs the wheel into an isolated temporary directory with pip.
3. Exercises all 8 proved Rattle functions in a fresh Python subprocess across
   NumPy buffers, PyTorch custom_ops + FakeTensorMode, aliasing checks,
   overflow/dtype checks, empty slices, and IEEE-754 rounding-mode preservation.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile


EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_WHEEL_DIR = EXAMPLE_DIR / "target" / "release" / "pyext"


def find_wheel(wheel_dir: Path) -> Path:
    wheels = sorted(wheel_dir.glob("python_proved_binary_dory-*.whl"))
    if not wheels:
        raise FileNotFoundError(
            f"no wheel found in {wheel_dir}; run `cargo rattle pyext --prove --no-cache "
            "--require-proved --wheel --torch-ops --release` first"
        )
    return wheels[-1]


CHILD_SCRIPT = r"""
import ctypes
import json
import numpy as np
import torch
import python_proved_binary_dory as bd

# 1. Proof attestation & RFC H1..H8 hypotheses
proof = bd.__rattle_proof__
assert proof["proved"] is True, proof
assert proof["axioms"] == [], proof
assert proof["proof_level"] == "A1-proved-mir-total", proof
assert len(proof["functions"]) == 8, len(proof["functions"])
assert len(bd.hypotheses()) == 8
summary = bd.proof_summary()
assert "PROVED" in summary and "axioms=0" in summary, summary

# 2. Family 1: binary_l1_scale_u64
assert bd.binary_l1_scale_u64(1000, 4) == 250
assert bd.binary_l1_scale_u64(1003, 4) == 250
assert bd.binary_l1_scale_u64(0, 16) == 0
try:
    bd.binary_l1_scale_u64(100, 0)
    raise AssertionError("expected ValueError for n=0")
except ValueError:
    pass

# 3. Family 2: binary_ste_clip_permille
assert bd.binary_ste_clip_permille(500, 1000, 777) == 777
assert bd.binary_ste_clip_permille(1000, 1000, 777) == 777
assert bd.binary_ste_clip_permille(1001, 1000, 777) == 0
try:
    bd.binary_ste_clip_permille(500, 0, 777)
    raise AssertionError("expected ValueError for bound=0")
except ValueError:
    pass

# 4. Family 3: symlog4_rank_step
assert bd.symlog4_rank_step(7, 1, 1) == 8
assert bd.symlog4_rank_step(8, 0, 1) == 7
assert bd.symlog4_rank_step(15, 1, 1) == 15
assert bd.symlog4_rank_step(0, 0, 1) == 0
assert bd.symlog4_rank_step(7, 1, 0) == 7
try:
    bd.symlog4_rank_step(16, 1, 1)
    raise AssertionError("expected ValueError for rank=16")
except ValueError:
    pass

# 5. Family 4 & 7: hysteresis_flip_admit
assert bd.hysteresis_flip_admit(500, 600, 2, 3) == (0, 0)
assert bd.hysteresis_flip_admit(700, 600, 0, 3) == (0, 1)
assert bd.hysteresis_flip_admit(700, 600, 1, 3) == (0, 2)
assert bd.hysteresis_flip_admit(700, 600, 2, 3) == (1, 0)
for bad in [(700, 600, 0, 0), (700, 600, 1000000, 3)]:
    try:
        bd.hysteresis_flip_admit(*bad)
        raise AssertionError(f"expected ValueError for {bad}")
    except ValueError:
        pass

# 6. Family 5 & 6: dory_elr_contraction_admit
# rho=700, eps=100 -> ceil(100000 / 300) = 334; alpha=50 clamped to a_min=100
bound, alpha = bd.dory_elr_contraction_admit(700, 100, 50, 100, 850)
assert bound == 334 and alpha == 100, (bound, alpha)
bound2, alpha2 = bd.dory_elr_contraction_admit(700, 100, 950, 100, 850)
assert bound2 == 334 and alpha2 == 850, (bound2, alpha2)
# Reject unstable Q1_0 rho >= 1000 and bad prelude anchor bands
for bad in [
    (1000, 100, 500, 100, 850),
    (1200, 100, 500, 100, 850),
    (700, 100001, 500, 100, 850),
    (700, 100, 500, 0, 850),
    (700, 100, 500, 900, 850),
    (700, 100, 500, 100, 1000),
]:
    try:
        bd.dory_elr_contraction_admit(*bad)
        raise AssertionError(f"expected ValueError for {bad}")
    except ValueError:
        pass

# 7. Family 7: gdp_householder_beta_admit
assert bd.gdp_householder_beta_admit(0) == 0
assert bd.gdp_householder_beta_admit(1000) == 1000
assert bd.gdp_householder_beta_admit(2000) == 2000
try:
    bd.gdp_householder_beta_admit(2001)
    raise AssertionError("expected ValueError for beta > 2.0")
except ValueError:
    pass

# 8. NumPy slice exports: symlog4_step_into & dory_core_hysteresis_flip_into
ranks = np.array([0, 7, 8, 15, 7], dtype=np.uint32)
dir_up = np.array([0, 1, 0, 1, 1], dtype=np.uint32)
move_ok = np.array([1, 1, 1, 1, 0], dtype=np.uint32)
out_ranks = np.zeros_like(ranks)
bd.symlog4_step_into(ranks, dir_up, move_ok, out_ranks)
assert out_ranks.tolist() == [0, 8, 7, 15, 7], out_ranks.tolist()

snr = np.array([500, 700, 700, 900], dtype=np.uint32)
cnt = np.array([11, 10, 11, 15], dtype=np.uint32)
flips = np.zeros_like(snr)
# h_base=3, k_loops=4 -> h_eff = 12 -> fires iff snr >= 600 and cnt + 1 >= 12
bd.dory_core_hysteresis_flip_into(snr, cnt, flips, 600, 3, 4)
assert flips.tolist() == [0, 0, 1, 1], flips.tolist()

# Empty slices
bd.symlog4_step_into(
    np.array([], dtype=np.uint32), np.array([], dtype=np.uint32),
    np.array([], dtype=np.uint32), np.array([], dtype=np.uint32),
)
bd.dory_core_hysteresis_flip_into(
    np.array([], dtype=np.uint32), np.array([], dtype=np.uint32),
    np.array([], dtype=np.uint32), 600, 3, 4,
)

# 9. RFC boundary guards: aliasing, non-contiguous, read-only, wrong dtype, overflow, bool
try:
    bd.symlog4_step_into(ranks, dir_up, move_ok, ranks)
    raise AssertionError("exact alias not rejected")
except ValueError as e:
    assert "aliased" in str(e), str(e)

shared = np.arange(8, dtype=np.uint32)
try:
    bd.dory_core_hysteresis_flip_into(shared[:5], np.zeros(5, dtype=np.uint32), shared[2:7], 600, 3, 4)
    raise AssertionError("partial overlap alias not rejected")
except ValueError as e:
    assert "aliased" in str(e), str(e)

try:
    bd.symlog4_step_into(shared[::2], np.ones(4, dtype=np.uint32), np.ones(4, dtype=np.uint32), np.zeros(4, dtype=np.uint32))
    raise AssertionError("non-contiguous slice not rejected")
except ValueError:
    pass

ro = np.zeros(5, dtype=np.uint32)
ro.flags.writeable = False
try:
    bd.symlog4_step_into(ranks, dir_up, move_ok, ro)
    raise AssertionError("read-only dst not rejected")
except ValueError:
    pass

try:
    bd.symlog4_step_into(np.ones(5, dtype=np.float32), dir_up, move_ok, out_ranks)
    raise AssertionError("wrong dtype not rejected")
except TypeError:
    pass

for bad_int in (-1, 1 << 64):
    try:
        bd.binary_l1_scale_u64(bad_int, 4)
        raise AssertionError(f"overflow not rejected for {bad_int}")
    except OverflowError:
        pass

try:
    bd.gdp_householder_beta_admit(True)
    raise AssertionError("bool accepted as u32")
except TypeError:
    pass

# 10. RFC H7: IEEE-754 rounding mode preserved across Rattle call
libm = ctypes.CDLL("libm.so.6")
FE_UPWARD = 0x800
orig_rm = libm.fegetround()
try:
    assert libm.fesetround(FE_UPWARD) == 0
    _ = bd.dory_elr_contraction_admit(700, 100, 500, 100, 850)
    assert libm.fegetround() == FE_UPWARD, f"float rounding mode clobbered: {libm.fegetround()}"
finally:
    libm.fesetround(orig_rm)

# 11. PyTorch custom_op + FakeTensorMode verification
ops = bd.register_torch_ops()
assert "python_proved_binary_dory::symlog4_step_into" in ops, ops
assert "python_proved_binary_dory::dory_core_hysteresis_flip_into" in ops, ops

t_r = torch.tensor([0, 7, 8, 15, 7], dtype=torch.uint32)
t_d = torch.tensor([0, 1, 0, 1, 1], dtype=torch.uint32)
t_m = torch.tensor([1, 1, 1, 1, 0], dtype=torch.uint32)
t_out = torch.ops.python_proved_binary_dory.symlog4_step_into(t_r, t_d, t_m)
assert t_out.dtype == torch.uint32 and t_out.tolist() == [0, 8, 7, 15, 7], t_out

t_snr = torch.tensor([500, 700, 700, 900], dtype=torch.uint32)
t_cnt = torch.tensor([11, 10, 11, 15], dtype=torch.uint32)
t_flips = torch.ops.python_proved_binary_dory.dory_core_hysteresis_flip_into(t_snr, t_cnt, 600, 3, 4)
assert t_flips.dtype == torch.uint32 and t_flips.tolist() == [0, 0, 1, 1], t_flips

from torch._subclasses.fake_tensor import FakeTensorMode
with FakeTensorMode():
    ft_r = torch.empty((16,), dtype=torch.uint32)
    ft_d = torch.empty((16,), dtype=torch.uint32)
    ft_m = torch.empty((16,), dtype=torch.uint32)
    ft_o = torch.ops.python_proved_binary_dory.symlog4_step_into(ft_r, ft_d, ft_m)
    assert tuple(ft_o.shape) == (16,) and ft_o.dtype == torch.uint32
    ft_f = torch.ops.python_proved_binary_dory.dory_core_hysteresis_flip_into(ft_r, ft_d, 600, 3, 4)
    assert tuple(ft_f.shape) == (16,) and ft_f.dtype == torch.uint32

print(json.dumps({
    "ok": True,
    "exports": len(proof["functions"]),
    "axioms": len(proof["axioms"]),
    "torch_ops": ops,
}))
"""


class TestProvedBinaryDoryPyext(unittest.TestCase):
    def test_wheel_record_pip_and_runtime(self) -> None:
        wheel = find_wheel(DEFAULT_WHEEL_DIR)
        with zipfile.ZipFile(wheel, "r") as zf:
            names = zf.namelist()
            rec_name = [n for n in names if n.endswith("/RECORD")][0]
            record_lines = zf.read(rec_name).decode("utf-8").splitlines()
            for line in record_lines:
                if not line.strip():
                    continue
                path, digest, size = line.split(",")
                if path == rec_name:
                    continue
                raw = zf.read(path)
                self.assertEqual(int(size), len(raw), path)
                expected = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
                self.assertEqual(digest, expected, path)

        with tempfile.TemporaryDirectory(prefix="rattle_bd_whl_") as tmp:
            site = Path(tmp) / "site"
            site.mkdir()
            pip_res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-deps", "--target", str(site), str(wheel)],
                capture_output=True, text=True,
            )
            self.assertEqual(pip_res.returncode, 0, pip_res.stdout + pip_res.stderr)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(site) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            run_res = subprocess.run(
                [sys.executable, "-B", "-c", CHILD_SCRIPT],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(run_res.returncode, 0, run_res.stdout + run_res.stderr)
            data = json.loads(run_res.stdout.strip().splitlines()[-1])
            self.assertTrue(data["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
