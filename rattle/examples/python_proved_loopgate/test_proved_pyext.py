#!/usr/bin/env python3
# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification of `python_proved_loopgate`:
1. Verifies PEP 427 wheel RECORD SHA-256 digests and A1 proof metadata.
2. Installs the wheel into an isolated temporary directory with pip.
3. Exercises all 8 proved Rattle functions in a fresh Python subprocess across
   NumPy buffers, PyTorch custom_ops + FakeTensorMode, aliasing checks,
   overflow/dtype checks, empty slices, and IEEE-754 rounding-mode preservation.
"""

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
    wheels = sorted(wheel_dir.glob("python_proved_loopgate-*.whl"))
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
import python_proved_loopgate as lg

# 1. Proof attestation & RFC H1..H8 hypotheses
proof = lg.__rattle_proof__
assert proof["proved"] is True, proof
assert proof["axioms"] == [], proof
assert proof["proof_level"] == "A1-proved-mir-total", proof
assert len(proof["functions"]) == 8, len(proof["functions"])
assert len(lg.hypotheses()) == 8
summary = lg.proof_summary()
assert "PROVED" in summary and "axioms=0" in summary, summary

# 2. gate_affine_permille: strict interiority [60, 650]
assert lg.gate_affine_permille(0, 60, 650) == 60
assert lg.gate_affine_permille(500, 60, 650) == 355
assert lg.gate_affine_permille(1000, 60, 650) == 650
assert lg.gate_affine_permille(999, 60, 650) < 650
for bad in [(500, 0, 650), (500, 700, 650), (500, 60, 1000), (1001, 60, 650)]:
    try:
        lg.gate_affine_permille(*bad)
        raise AssertionError(f"expected ValueError for {bad}")
    except ValueError:
        pass

# 3. gate_deriv_permille: strictly positive on all interior 0 < s < 1000
assert lg.gate_deriv_permille(500, 60, 650) == 590 * 500 * 500
assert lg.gate_deriv_permille(1, 60, 650) > 0
assert lg.gate_deriv_permille(999, 60, 650) > 0
assert lg.gate_deriv_permille(0, 60, 650) == 0
for bad in [(500, 650, 650), (500, 60, 1000), (1001, 60, 650)]:
    try:
        lg.gate_deriv_permille(*bad)
        raise AssertionError(f"expected ValueError for {bad}")
    except ValueError:
        pass

# 4. check_anti_collapse_eq: restoring margin > 0 in restoring zone, 0 outside
# m=100, delta=590, lam=10, s=100 -> collapse = 100*590*100*900 = 5_310_000_000
# restore = 10*1000*800 = 8_000_000 -> outside restoring zone => margin 0
assert lg.check_anti_collapse_eq(100, 590, 10, 100) == 0
# m=10, delta=590, lam=2000, s=100 -> collapse = 531_000_000, restore = 1_600_000_000 => margin 1_069_000_000
m_pos = lg.check_anti_collapse_eq(10, 590, 2000, 100)
assert m_pos == 1_069_000_000, m_pos
for bad in [(10001, 10, 10, 10), (10, 1001, 10, 10), (10, 10, 10001, 10), (10, 10, 10, 501)]:
    try:
        lg.check_anti_collapse_eq(*bad)
        raise AssertionError(f"expected ValueError for {bad}")
    except ValueError:
        pass

# 5. barrier_grad_abs_permille: bounded <= lam and exact zero at midpoint s=500
assert lg.barrier_grad_abs_permille(1000, 500) == 0
assert lg.barrier_grad_abs_permille(1000, 0) == 1000
assert lg.barrier_grad_abs_permille(1000, 1000) == 1000
assert lg.barrier_grad_abs_permille(1000, 250) == 500
for bad in [(1000, 1001), (100001, 500)]:
    try:
        lg.barrier_grad_abs_permille(*bad)
        raise AssertionError(f"expected ValueError for {bad}")
    except ValueError:
        pass

# 6. project_momentum_dir: clears into-boundary latch, preserves escape & interior
assert lg.project_momentum_dir(1, 1) == 0  # floor + downward -> cleared
assert lg.project_momentum_dir(1, 2) == 2  # floor + upward   -> preserved
assert lg.project_momentum_dir(2, 2) == 0  # ceil  + upward   -> cleared
assert lg.project_momentum_dir(2, 1) == 1  # ceil  + downward -> preserved
assert lg.project_momentum_dir(0, 1) == 1  # interior         -> preserved
assert lg.project_momentum_dir(0, 2) == 2

# 7. elr_loop_conn_admit: Dory 2.0 ELR Eq. 2 + Loop Connections admission
assert lg.elr_loop_conn_admit(400, 500, 250, 60, 850) == 200
assert lg.elr_loop_conn_admit(10, 1000, 1000, 60, 850) == 60    # clamped to beta_min
assert lg.elr_loop_conn_admit(999, 1000, 500, 60, 850) == 850   # clamped to beta_max
for bad in [
    (400, 500, 250, 0, 850),
    (400, 500, 250, 900, 850),
    (400, 500, 250, 60, 1000),
    (400, 1001, 250, 60, 850),
    (400, 500, 1001, 60, 850),
]:
    try:
        lg.elr_loop_conn_admit(*bad)
        raise AssertionError(f"expected ValueError for {bad}")
    except ValueError:
        pass

# 8. NumPy slice exports: depth_budget_rescale_into & seq_mean_hinge_mask_into
g_in = np.array([300, 300, 300, 300, 300], dtype=np.uint32)
g_out = np.zeros_like(g_in)
lg.depth_budget_rescale_into(g_in, g_out, 500)
assert g_out.tolist() == [100, 100, 100, 100, 100], g_out.tolist()
assert int(g_out.sum()) <= 500

# Within budget -> unchanged
g_within = np.array([80, 90, 100, 110, 120], dtype=np.uint32)
lg.depth_budget_rescale_into(g_within, g_out, 500)
assert g_out.tolist() == g_within.tolist(), g_out.tolist()

# Sequence-mean monotonic hinge mask with ignore_index = -100
targets = np.array([10, -100, 20, 30, 40, 50, -100, 60], dtype=np.int64)
seq_active = np.array([1, 0], dtype=np.uint32)
w_out = np.zeros(8, dtype=np.uint32)
lg.seq_mean_hinge_mask_into(targets, seq_active, w_out, 250, 4)
assert w_out.tolist() == [250, 0, 250, 250, 0, 0, 0, 0], w_out.tolist()

# Empty slices
lg.depth_budget_rescale_into(np.array([], dtype=np.uint32), np.array([], dtype=np.uint32), 500)
lg.seq_mean_hinge_mask_into(
    np.array([], dtype=np.int64), np.array([], dtype=np.uint32), np.array([], dtype=np.uint32), 250, 4
)

# 9. RFC boundary guards: exact alias, partial overlap, non-contiguous, read-only, wrong dtype, overflow, bool
try:
    lg.depth_budget_rescale_into(g_in, g_in, 500)
    raise AssertionError("exact alias not rejected")
except ValueError as e:
    assert "aliased" in str(e), str(e)

shared = np.arange(8, dtype=np.uint32) * 50
try:
    lg.depth_budget_rescale_into(shared[:5], shared[2:7], 500)
    raise AssertionError("partial overlap alias not rejected")
except ValueError as e:
    assert "aliased" in str(e), str(e)

try:
    lg.depth_budget_rescale_into(shared[::2], np.zeros(4, dtype=np.uint32), 500)
    raise AssertionError("non-contiguous slice not rejected")
except ValueError:
    pass

ro = np.zeros(4, dtype=np.uint32)
ro.flags.writeable = False
try:
    lg.depth_budget_rescale_into(np.ones(4, dtype=np.uint32) * 100, ro, 500)
    raise AssertionError("read-only dst not rejected")
except ValueError:
    pass

try:
    lg.depth_budget_rescale_into(np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.uint32), 500)
    raise AssertionError("wrong dtype not rejected")
except TypeError:
    pass

for bad_int in (-1, 1 << 64):
    try:
        lg.check_anti_collapse_eq(bad_int, 10, 10, 10)
        raise AssertionError(f"overflow not rejected for {bad_int}")
    except OverflowError:
        pass

try:
    lg.gate_affine_permille(True, 60, 650)
    raise AssertionError("bool accepted as u32")
except TypeError:
    pass

# 10. RFC H7: IEEE-754 rounding mode preserved across Rattle call
libm = ctypes.CDLL("libm.so.6")
FE_UPWARD = 0x800
orig_rm = libm.fegetround()
try:
    assert libm.fesetround(FE_UPWARD) == 0
    _ = lg.gate_affine_permille(500, 60, 650)
    assert libm.fegetround() == FE_UPWARD, f"float rounding mode clobbered: {libm.fegetround()}"
finally:
    libm.fesetround(orig_rm)

# 11. PyTorch custom_op + FakeTensorMode verification
ops = lg.register_torch_ops()
assert "python_proved_loopgate::depth_budget_rescale_into" in ops, ops
assert "python_proved_loopgate::seq_mean_hinge_mask_into" in ops, ops

t_g = torch.tensor([300, 300, 300, 300, 300], dtype=torch.uint32)
t_g_out = torch.ops.python_proved_loopgate.depth_budget_rescale_into(t_g, 500)
assert t_g_out.dtype == torch.uint32 and t_g_out.tolist() == [100, 100, 100, 100, 100], t_g_out

t_tgt = torch.tensor([10, -100, 20, 30, 40, 50, -100, 60], dtype=torch.int64)
t_act = torch.tensor([1, 0], dtype=torch.uint32)
t_w = torch.ops.python_proved_loopgate.seq_mean_hinge_mask_into(t_tgt, t_act, 250, 4)
assert t_w.dtype == torch.uint32 and t_w.tolist() == [250, 0, 250, 250, 0, 0, 0, 0], t_w

from torch._subclasses.fake_tensor import FakeTensorMode
with FakeTensorMode():
    f_g = torch.empty((5,), dtype=torch.uint32)
    f_g_out = torch.ops.python_proved_loopgate.depth_budget_rescale_into(f_g, 500)
    assert tuple(f_g_out.shape) == (5,) and f_g_out.dtype == torch.uint32

    f_tgt = torch.empty((16,), dtype=torch.int64)
    f_act = torch.empty((2,), dtype=torch.uint32)
    f_w = torch.ops.python_proved_loopgate.seq_mean_hinge_mask_into(f_tgt, f_act, 250, 8)
    assert tuple(f_w.shape) == (16,) and f_w.dtype == torch.uint32

print(json.dumps({"ok": True, "proof_summary": summary, "torch_ops": ops}))
"""


class ProvedLoopGatePyextTest(unittest.TestCase):
    def test_wheel_record_install_and_runtime(self):
        whl_dir = Path(os.environ.get("RATTLE_PYEXT_WHEEL_DIR", str(DEFAULT_WHEEL_DIR)))
        whl = find_wheel(whl_dir)

        with zipfile.ZipFile(whl, "r") as zf:
            names = set(zf.namelist())
            rec_names = [n for n in names if n.endswith(".dist-info/RECORD")]
            self.assertEqual(len(rec_names), 1)
            record = zf.read(rec_names[0]).decode("utf-8")
            for line in record.splitlines():
                if not line.strip():
                    continue
                arc, digest_spec, size_s = line.split(",")
                self.assertIn(arc, names)
                if not digest_spec:
                    self.assertEqual(arc, rec_names[0])
                    continue
                payload = zf.read(arc)
                self.assertEqual(int(size_s), len(payload))
                expected = "sha256=" + base64.urlsafe_b64encode(
                    hashlib.sha256(payload).digest()
                ).rstrip(b"=").decode("ascii")
                self.assertEqual(digest_spec, expected, f"RECORD mismatch for {arc}")

            proof_entries = [n for n in names if n.endswith(".dist-info/rattle_proof.json")]
            self.assertEqual(len(proof_entries), 1)
            proof_doc = json.loads(zf.read(proof_entries[0]).decode("utf-8"))
            self.assertTrue(proof_doc["proved"])
            self.assertEqual(proof_doc["axioms"], [])
            self.assertEqual(proof_doc["proof_level"], "A1-proved-mir-total")

        with tempfile.TemporaryDirectory(prefix="rattle_loopgate_pyext_install_") as tmp:
            site = Path(tmp) / "site"
            pip_res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(site), str(whl)],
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
