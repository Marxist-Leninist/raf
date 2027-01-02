# Formally Proved Python / NumPy / PyTorch Extension (`python_proved_lrgov`)

This example demonstrates **`cargo rattle pyext`** end-to-end with **real Rattle logical code proofs** (`cargo rattle prove --no-cache`), **zero `unsafe`**, **zero axioms**, and **100% `#[total]`** exported `extern "C"` functions implementing the AGILLM-3 Forever-Training LR Governor, anti-self-lock live hotload gate, loop-gate clamping, KV budget check, and overflow-safe FFI buffer-disjointness predicate.

Unlike `examples/python` (which uses `unsafe extern "C"` raw pointers and `proved = False`), every exported function here takes safe Rattle scalars, `&mut T` out-references, or safe `&[T]` / `&mut [T]` slices, so **`cargo rattle prove --no-cache` proves all 8 exports directly from `.rt` source**.

## Exported Proved Functions (`src/lib.rt`)

1. `clamp_u64(x, lo, hi) -> u64` — exact total clamping (`lo <= result <= hi` when `lo <= hi`, `lo` when `hi < lo`).
2. `govern_lr_step(prev_lr, target_lr, lr_min, lr_max, max_up_num, max_down_num, scale, loss_spike, out_lr: &mut u64) -> u32` — proves forever non-collapse floor (`lr_min <= out_lr`), ceiling (`out_lr <= lr_max`), positivity, and loss-spike brake (`loss_spike != 0 => out_lr <= prev_lr`).
3. `govern_lr_batch_into(prev_lrs: &[u64], target_lrs: &[u64], out_lrs: &mut [u64], ...) -> u32` — zero-`unsafe` vectorized NumPy / PyTorch batch governor.
4. `hotload_admit(micro, active_rev, next_rev, mode, lr_val, lr_min, lr_max) -> u32` — proves step-boundary isolation (`micro != 0 => 0`), monotone revisions, bounds safety, and **anti-self-lock liveness** for both manual override (`mode = 0`) and governor (`mode = 1`).
5. `clamp_gamma_permille(raw_g, g_min, g_max, out_g: &mut u32) -> u32` — proves loop gate stays strictly inside `(0, 1000)`.
6. `clamp_gammas_into(raw_gs: &[u32], out_gs: &mut [u32], g_min, g_max) -> u32` — zero-`unsafe` vectorized NumPy / PyTorch loop-gate clamp.
7. `gov_kv_slots(k_gov, core_layers, out_slots: &mut u32) -> u32` — proves `24 <= out_slots <= 72` for `2 <= k_gov <= 6` and 12 recurrent core layers.
8. `check_disjoint_ranges(a_start, a_len, b_start, b_len) -> u32` — formally proved overflow-safe memory-range disjointness check matching the Python FFI alias guard.

## Build, Prove, Package, and Test


The `proof-harness` binary supplies the whole-program proof context required by
`cargo rattle status --json`. The library has no heap allocation and does not define
a second global allocator; the binary's standard runtime owns it. The older
`proof_receipt.json` records a library-only run and should not be relied on as a
current whole-program attestation. The commands below regenerate and verify one.
The A1 evidence covers source MIR/contracts, not the actual specialized shared
object or the generated C/Python bridge.

```sh
cargo rattle pyext --prove --no-cache --require-proved --wheel --torch-ops --release
python3 test_proved_pyext.py -v
python3 verify_mutants.py
```

## Boundary Honesty (RFC 0000-python-interop, Level A1)

All 8 Rattle functions are proved at the MIR/contract level with zero axioms (`__rattle_proof__["proof_level"] == "A1-proved-mir-total"`). At the Python process boundary, hypotheses H1–H8 from [`rfcs/0000-python-interop.md`](../../../rfcs/0000-python-interop.md) still apply (CPython, NumPy/PyTorch buffer export, generated C abi3 shim, and system C compiler/linker are trusted); inspect them at runtime via `python_proved_lrgov.hypotheses()` and `python_proved_lrgov.__rattle_proof__`.
