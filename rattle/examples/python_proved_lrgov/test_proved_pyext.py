#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end verification of `python_proved_lrgov`:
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
    wheels = sorted(wheel_dir.glob("python_proved_lrgov-*.whl"))
    if not wheels:
        raise FileNotFoundError(
            f"no wheel found in {wheel_dir}; run `cargo rattle pyext --prove --no-cache "
            "--require-proved --wheel --torch-ops --release` first"
        )
    return wheels[-1]


CHILD_SCRIPT = r"""
import ctypes
import json
import sys
import numpy as np
import torch
import python_proved_lrgov as gov

# 1. Proof attestation & RFC H1..H8 hypotheses
proof = gov.__rattle_proof__
assert proof["proved"] is True, proof
assert proof["axioms"] == [], proof
assert proof["proof_level"] == "A1-proved-mir-total", proof
assert len(proof["functions"]) == 8, len(proof["functions"])
assert len(gov.hypotheses()) == 8
summary = gov.proof_summary()
assert "PROVED" in summary and "axioms=0" in summary, summary

# 2. clamp_u64
assert gov.clamp_u64(5, 10, 20) == 10
assert gov.clamp_u64(15, 10, 20) == 15
assert gov.clamp_u64(99, 10, 20) == 20
assert gov.clamp_u64(15, 30, 20) == 30  # total fallback when hi < lo

# 3. govern_lr_step (1e-12 units: 3e-5 = 30_000_000)
# Normal climb: 30M -> target 45M, max_up=1150/1000 => capped at 34_500_000
assert gov.govern_lr_step(30_000_000, 45_000_000, 12_000_000, 95_000_000, 1150, 750, 1000, 0) == 34_500_000
# Loss-spike brake: target 45M with loss_spike=1 MUST stay <= prev_lr (30M)
assert gov.govern_lr_step(30_000_000, 45_000_000, 12_000_000, 95_000_000, 1150, 750, 1000, 1) == 30_000_000
# Loss-spike decay: target 10M with max_down=750/1000 => 22_500_000 (above floor 12M)
assert gov.govern_lr_step(30_000_000, 10_000_000, 12_000_000, 95_000_000, 1150, 750, 1000, 1) == 22_500_000
# Forever floor: never drops below lr_min=12M even when prev_lr=13M and target=1
assert gov.govern_lr_step(13_000_000, 1, 12_000_000, 95_000_000, 1150, 750, 1000, 1) == 12_000_000
# Invalid config (lr_min == 0) raises ValueError
for bad in [
    (30_000_000, 30_000_000, 0, 95_000_000, 1150, 750, 1000, 0),
    (30_000_000, 30_000_000, 95_000_000, 12_000_000, 1150, 750, 1000, 0),
    (30_000_000, 30_000_000, 12_000_000, 95_000_000, 900, 750, 1000, 0),
]:
    try:
        gov.govern_lr_step(*bad)
        raise AssertionError(f"expected ValueError for {bad}")
    except ValueError:
        pass

# 4. hotload_admit (anti-self-lock liveness + step-boundary + monotone rev)
assert gov.hotload_admit(0, 5, 6, 0, 48_000_000, 12_000_000, 95_000_000) == 1  # manual OK
assert gov.hotload_admit(0, 6, 7, 1, 35_000_000, 12_000_000, 95_000_000) == 1  # governor OK
assert gov.hotload_admit(1, 7, 8, 0, 48_000_000, 12_000_000, 95_000_000) == 0  # mid-accum rejected
assert gov.hotload_admit(0, 7, 7, 0, 48_000_000, 12_000_000, 95_000_000) == 0  # stale rev rejected
assert gov.hotload_admit(0, 7, 8, 0, 5_000_000, 12_000_000, 95_000_000) == 0   # below floor rejected
assert gov.hotload_admit(0, 7, 8, 2, 48_000_000, 12_000_000, 95_000_000) == 0  # unknown mode rejected

# 5. clamp_gamma_permille + gov_kv_slots + check_disjoint_ranges
assert gov.clamp_gamma_permille(10, 60, 850) == 60
assert gov.clamp_gamma_permille(420, 60, 850) == 420
assert gov.clamp_gamma_permille(999, 60, 850) == 850
assert gov.gov_kv_slots(4, 12) == 48
assert gov.gov_kv_slots(6, 12) == 72
try:
    gov.gov_kv_slots(7, 12)
    raise AssertionError("expected ValueError for k_gov=7")
except ValueError:
    pass
assert gov.check_disjoint_ranges(100, 50, 150, 50) == 1
assert gov.check_disjoint_ranges(100, 50, 149, 50) == 0
assert gov.check_disjoint_ranges(100, 0, 100, 50) == 1
assert gov.check_disjoint_ranges((1 << 64) - 10, 20, 0, 5) == 0  # wraparound rejected

# 6. NumPy batch slices (govern_lr_batch_into & clamp_gammas_into)
prev = np.array([30_000_000, 140_000_000, 13_000_000, 50_000_000], dtype=np.uint64)
targ = np.array([60_000_000, 200_000_000, 1_000_000,  20_000_000], dtype=np.uint64)
out = np.zeros_like(prev)
gov.govern_lr_batch_into(prev, targ, out, 12_000_000, 95_000_000, 1150, 750, 1000, 0)
assert out.tolist() == [34_500_000, 95_000_000, 12_000_000, 37_500_000], out.tolist()

# Spike mode on batch: none may exceed prev when prev in [lr_min, lr_max]
gov.govern_lr_batch_into(prev, targ, out, 12_000_000, 95_000_000, 1150, 750, 1000, 1)
assert out[0] == 30_000_000 and out[3] == 37_500_000, out.tolist()

raw_g = np.array([0, 60, 220, 999, 5000], dtype=np.uint32)
out_g = np.zeros_like(raw_g)
gov.clamp_gammas_into(raw_g, out_g, 60, 850)
assert out_g.tolist() == [60, 60, 220, 850, 850], out_g.tolist()

# Empty slices (zero-length non-null sentinel)
gov.clamp_gammas_into(np.array([], dtype=np.uint32), np.array([], dtype=np.uint32), 60, 850)
gov.govern_lr_batch_into(
    np.array([], dtype=np.uint64), np.array([], dtype=np.uint64), np.array([], dtype=np.uint64),
    12_000_000, 95_000_000, 1150, 750, 1000, 0,
)

# 7. RFC §2 boundary guards: aliasing (exact + partial overlap), non-contiguous, read-only, wrong dtype, overflow
# Exact alias
try:
    gov.clamp_gammas_into(raw_g, raw_g, 60, 850)
    raise AssertionError("exact alias not rejected")
except ValueError as e:
    assert "aliased" in str(e), str(e)
# Partial slice overlap
shared = np.arange(8, dtype=np.uint32) * 100
try:
    gov.clamp_gammas_into(shared[:5], shared[2:7], 60, 850)
    raise AssertionError("partial overlap alias not rejected")
except ValueError as e:
    assert "aliased" in str(e), str(e)
# Non-contiguous slice
try:
    gov.clamp_gammas_into(shared[::2], np.zeros(4, dtype=np.uint32), 60, 850)
    raise AssertionError("non-contiguous slice not rejected")
except ValueError:
    pass
# Read-only destination
ro = np.zeros(4, dtype=np.uint32)
ro.flags.writeable = False
try:
    gov.clamp_gammas_into(np.ones(4, dtype=np.uint32), ro, 60, 850)
    raise AssertionError("read-only dst not rejected")
except ValueError:
    pass
# Wrong dtype
try:
    gov.clamp_gammas_into(np.ones(4, dtype=np.float32), np.zeros(4, dtype=np.uint32), 60, 850)
    raise AssertionError("wrong dtype not rejected")
except TypeError:
    pass
# Integer overflow & bool rejection
for bad_int in (-1, 1 << 64):
    try:
        gov.clamp_u64(bad_int, 0, 10)
        raise AssertionError(f"overflow not rejected for {bad_int}")
    except OverflowError:
        pass
try:
    gov.clamp_u64(True, 0, 10)
    raise AssertionError("bool accepted as u64")
except TypeError:
    pass

# 8. RFC H7: IEEE-754 rounding mode preserved across Rattle call
libm = ctypes.CDLL("libm.so.6")
FE_TONEAREST = 0x0
FE_UPWARD = 0x800
orig_rm = libm.fegetround()
try:
    assert libm.fesetround(FE_UPWARD) == 0
    _ = gov.clamp_u64(42, 10, 100)
    assert libm.fegetround() == FE_UPWARD, f"float rounding mode clobbered: {libm.fegetround()}"
finally:
    libm.fesetround(orig_rm)

# 9. PyTorch custom_op + FakeTensorMode verification
ops = gov.register_torch_ops()
assert "python_proved_lrgov::govern_lr_batch_into" in ops, ops
assert "python_proved_lrgov::clamp_gammas_into" in ops, ops

t_prev = torch.tensor([30_000_000, 13_000_000], dtype=torch.uint64)
t_targ = torch.tensor([60_000_000, 1_000_000], dtype=torch.uint64)
t_next = torch.ops.python_proved_lrgov.govern_lr_batch_into(
    t_prev, t_targ, 12_000_000, 95_000_000, 1150, 750, 1000, 0
)
assert t_next.dtype == torch.uint64 and t_next.tolist() == [34_500_000, 12_000_000], t_next

t_g = torch.tensor([5, 180, 950], dtype=torch.uint32)
t_g_out = torch.ops.python_proved_lrgov.clamp_gammas_into(t_g, 60, 850)
assert t_g_out.dtype == torch.uint32 and t_g_out.tolist() == [60, 180, 850], t_g_out

# FakeTensorMode meta tracing (required for torch.compile / torch.export)
from torch._subclasses.fake_tensor import FakeTensorMode
with FakeTensorMode():
    f_prev = torch.empty((16,), dtype=torch.uint64)
    f_targ = torch.empty((16,), dtype=torch.uint64)
    f_out = torch.ops.python_proved_lrgov.govern_lr_batch_into(
        f_prev, f_targ, 12_000_000, 95_000_000, 1150, 750, 1000, 0
    )
    assert tuple(f_out.shape) == (16,) and f_out.dtype == torch.uint64

print(json.dumps({"ok": True, "proof_summary": summary, "torch_ops": ops}))
"""


class ProvedPyextWheelTest(unittest.TestCase):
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

        with tempfile.TemporaryDirectory(prefix="rattle_pyext_install_") as tmp:
            site = Path(tmp) / "site"
            pip_res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--target", str(site), str(whl)],
                capture_output=True, text=True,
            )
            self.assertEqual(pip_res.returncode, 0, pip_res.stdout + pip_res.stderr)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(site) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            run_res = subprocess.run(
                [sys.executable, "-c", CHILD_SCRIPT],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(run_res.returncode, 0, run_res.stdout + run_res.stderr)
            data = json.loads(run_res.stdout.strip().splitlines()[-1])
            self.assertTrue(data["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
