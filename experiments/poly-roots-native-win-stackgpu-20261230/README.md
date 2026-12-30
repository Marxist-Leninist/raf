# Native Windows CPU + NVIDIA GPU (`stack/gpu`) Pure-Rattle Polynomial Root Solver

## Exact Proof vs. Hardware Qualification Boundary

- **Proved natively on Windows 11 (`x86_64-windows` MIR verdict, zero WSL, zero Linux VM, zero axioms, zero `unsafe`):**
  - `proved_win_core/` proves all **22 `#[total]` kernels** (all 16 PR #1216 `proved_core` arithmetic/sign/winding/zero-exclusion/disjointness/degree kernels + 6 bounded GPU exact `64x64->128` limb multiply, `u128` comparison, `2^62 - 1` / `2^30` domain guards, fail-closed GPU status taxonomy, and gated delta output) plus **12 AnTT mathematical theorems** (including `gpu_status_fail_closed`).
  - Verified natively on Windows 11 via `windows_prove.py` + `rattle.exe --target x86_64-windows` (`assumed, and not proved: none (0 foreign functions)`, 41s), with **4/4 negative proof mutants rejected** natively on Windows (`m1_add_carry_dropped`, `m2_mul_u64_wide_dropped_carry`, `m3_gpu_coord_domain_off_by_one`, `m4_gpu_status_silent_bypass_overflow`).
- **Hardware-qualified on Windows 11 AMD64 + NVIDIA RTX 2060 (`sm_75`), NOT machine-code proved:**
  - Native Windows PE `.exe` binaries (`poly_roots_win_native.exe`), `stack/gpu` `LoadLibraryExW("nvcuda.dll", SYSTEM32)` driver calls (`4` foreign functions), `cargo-rattle.exe ptx --target sm_75` (`emit_ptx.exe`), `ptxas.exe -arch=sm_75 -O3`, and physical RTX 2060 GPU execution are **hardware-tested, not machine-code proved** (matching Rattle's threat model and `stack/gpu/README.md`).
  - Arbitrary-precision polynomial root isolation (`solve`) and any contour edge whose common-denominator integer scaling exceeds `|v| <= 2^62 - 1` are **NOT** claimed to be GPU-native: out-of-domain edges explicitly trigger `STATUS_FALLBACK_CPU (2)` on the GPU and route automatically to exact arbitrary-precision `poly_roots_core` CPU verification (`bigint.rt`). On GPU-less Windows machines (`gpu::Error::NoDriver` / `CUDA_ERROR_NO_DEVICE`) or with `--cpu`, `verify-gpu` seamlessly falls back to exact native Windows CPU verification.

## Verified Results (Physical Windows 11 AMD64 · NVIDIA GeForce RTX 2060 · Driver 610.88)

| Check | Result | Artifact / Metric |
| :--- | :--- | :--- |
| Native Windows MIR Verdict (`proved_win_core`) | **PROVED (0 axioms)** | `receipts/poly_win_core.windows.verdict` (22 `#[total]` kernels, 12 AnTT theorems, 41s) |
| Native Windows Negative Proof Mutants | **4 / 4 REJECTED** | `receipts/win-proof-mutants-receipt.json` (`verdict_written: false` on all 4) |
| Native Windows PTX Emission (`cargo-rattle.exe ptx --target sm_75`) | **PASS (0 spills)** | `poly_roots_win_gpu.ptx` (`sha256: 6ce40ace...dbcb`), `ptxas` `sm_75` CUBIN (`3f65ddaf...914a`, 32/28 regs, 0 stack/spill) |
| Native Windows `stack/gpu-core` + `stack/gpu` Tests (RTX 2060 `sm_75`) | **6/6 + 7/7 PASS** | `cargo-rattle.exe test --offline` on Windows 11 RTX 2060 (`nvcuda.dll`) |
| Standalone Native `.exe` Build (`poly_roots_win_native.exe`) | **PASS (5.92s)** | `720,896 B`, `sha256: ce6e286d60bdad1ed35511bba210ccfc702fb645dd3b75c32466098f3a9e6fe6` (zero Python at runtime) |
| `platform_smoke.py --target windows-x86_64` | **11 / 11 PASS** | Bit-identical `certificate_sha256: 26706940407dd8cd4e4685a3fd6306ced8b9334bbeaa6176d5559fc6a09a4313` |
| Native `.exe` `gpu-selftest` (Zero Python, `stack/gpu` `nvcuda.dll`) | **PASS (0 mismatches)** | 16,032 adversarial 124-bit edges (`0.2191 ms`), 5,000 Horner pts (`0.3605 ms`), 100k edges (`0.1925 ms`, `519.5M` edges/s), `3/3` live GPU mutants caught |
| Full 27-Polynomial Native CPU + `stack/gpu` Hybrid Qualification | **27 / 27 PASS** | 131 distinct / 222 mult roots; 262 contours (`156` GPU + `106` auto bigint CPU fallback), 1,333 edges (`785` GPU + `548` auto fallback), `6.0124 ms` total GPU kernel time; `verify-gpu --cpu` 27/27 PASS |
| Corrupted Certificate Rejection (CPU + `stack/gpu`) | **237 / 237 REJECTED** | Rejected identically by both `verify` and `verify-gpu` (incl. duplicate-box forged certs) |
| Unsupported Inputs + `ray` CLI Checks | **6/6 + 27+8 PASS** | `receipts/native-win-27poly-stackgpu-receipt.json` |

## Reproducible Native Windows 11 Commands

```powershell
# 1. Native Windows MIR Verdict proof (zero WSL, zero Linux VM, 0 axioms)
python windows_prove.py --rattle rattle.exe --work-dir C:\ML\SG\rattle-win-prove-cache --threads 8 `
  prove --crate poly_win_core=proved_win_core --output poly_win_core.windows.verdict

# 2. Native Windows 4-mutant negative proof check
python run_win_proof_mutants.py

# 3. Emit sm_75 PTX natively on Windows via cargo-rattle.exe ptx (zero hand-written PTX)
cargo-rattle.exe ptx --manifest-path gpu_kernels\Rattle.json --target sm_75 --offline -o poly_roots_win_gpu.ptx
ptxas.exe -arch=sm_75 -O3 -v poly_roots_win_gpu.ptx -o poly_roots_win_gpu.sm75.cubin

# 4. Qualify stack/gpu-core and stack/gpu natively on Windows RTX 2060
cargo-rattle.exe test --manifest-path ..\..\stack\gpu-core\Rattle.json --offline
cargo-rattle.exe test --manifest-path ..\..\stack\gpu\Rattle.json --offline

# 5. Build and run standalone native Windows CPU+GPU executable (zero Python at runtime)
cargo-rattle.exe build --release --manifest-path poly_roots_win_native\Rattle.json --offline
poly_roots_win_native\target\release\poly_roots_win_native.exe self-test
poly_roots_win_native\target\release\poly_roots_win_native.exe gpu-selftest --ptx poly_roots_win_gpu.ptx

# 6. Full 27-polynomial + 237-corrupt-certificate native Windows CPU & stack/gpu qualification
python qualify_native_win_exe.py
```
