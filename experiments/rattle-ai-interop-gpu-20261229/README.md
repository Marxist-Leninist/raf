# Rattle Multi-Language AI & GPU Interop (`rattle-ai-interop-gpu-20261229`)

Extends [`experiments/tensor-metadata-interop-20261229`](../tensor-metadata-interop-20261229) from x86-64 scalar metadata checks to **physically qualified multi-language AI interoperability (Python/PyTorch, NumPy, C17, C++20, Rust) + DLPack v1.0 + real Jetson AGX Orin SM87 CUDA execution**, gated by **machine-checked zero-axiom AnTT proofs** and **native AArch64 `rattle-cert` certification**.

## What Is Proved & Qualified

1. **Machine-Checked Zero-Axiom AnTT Proofs (`antt_proofs/ptx_model_v2/`)**:
   - Extends `PTXModelV2` (`subF32`, div-by-zero-safe `remU32`, 16-byte-aligned 128-bit `ldGlobalV4F32`/`stGlobalV4F32`) with [`TensorInteropABI.antt`](antt_proofs/ptx_model_v2/src/TensorInteropABI.antt):
     - **Theorem 1**: 16-byte vector alignment preservation & rejection of misaligned offsets (`+2/+4/+8/+12`).
     - **Theorem 2**: Half-open byte-interval disjointness `[a0, a0+aLen) ∩ [b0, b0+bLen) = ∅` rejecting overlapping output/input aliases.
     - **Theorem 3**: Ceiling launch-grid coverage & 128-bit vector lane in-bounds safety for `BF16×8` and `F32×4`.
     - **Theorem 4**: End-to-end fail-closed `admitDBlockContract` rejecting invalid device, dtype, alignment, vector length, broadcast divisor, and aliasing.
   - Checked with `antt check --no-cache .` in `4.09s` (**0 rejected, 0 holes, 0 axioms**); **`4/4` deliberate negative FFI proof mutants rejected** on proof mismatch (`mutants_interop/`).
2. **Certified Native AArch64 Gate ELF (`certified_arm64/ffi_gate_cert.rt`)**:
   - Built & verified via `rattle-cert` on Jetson ARM64 (`776 B` static ELF, SHA-256 `c48aa1d5f3238017619666b1f97fc96402ecdf1bf2f7549e6a250d906fadb33d`, native exit `32`, `check_rc=0`).
3. **General C17 / DLPack v1.0 + CUDA Driver ABI (`c_abi/rattle_ai_interop.h`, `c_abi/rattle_ai_interop.c`)**:
   - Zero external dependencies (embedded pure-C RFC 6234 SHA-256 CUBIN attestation + dynamic `dlopen("libcuda.so.1")`).
   - Enforces every AnTT-proved precondition fail-closed before launching the verified SM87 CUBIN (`638e333e734deb2111c9cb513f07507075e8d3d4bd5a677fabdd1a033dc63860`).
   - Compiled cleanly with `-std=c17 -O2 -Wall -Wextra -Werror -fPIC -shared` on **both AArch64 (Jetson AGX Orin) and x86-64 (GETH)**.
4. **Physical Multi-Language AI Qualification on Jetson AGX Orin SM87 (`Orin`)**:
   - **Python + PyTorch (`2.14.1+cu130`) + NumPy (`2.6.0`)**: zero-copy `to_dlpack`/`__dlpack__`, differentiable `torch.autograd.Function` fwd/bwd:
     - `dblock_mix_bf16` max abs diff `0.015625`, `dblock_mix_f32` `4.768e-07`, `gated_residual_bf16` `0.007812`, `loop_mix_bf16` `0.015625`, `euler_lerp_f32` `2.384e-07`, autograd backward `gpre=0.0` / `grec=0.0`.
     - **`10/10` adversarial negative guards rejected fail-closed** (aliasing, partial slice overlap, wrong dtype, CPU NumPy → CUDA, unaligned `numel=1025`, non-contiguous transpose, shape mismatch, bad broadcast dim, misaligned `+2B` offset, bad CUBIN SHA-256).
   - **C++20 Native CUDA Client (`cpp/test_cpp_cuda_interop.cpp`, zero Python)**: `dblock_f32` max diff `3.232e-07`, `euler_f32` max diff `5.96e-08`, `3/3` negative guards rejected, `2` GPU launches.
   - **Rust Native CUDA Client (`rust/test_rust_cuda_interop.rs`, zero Python, `#[repr(C)]` DLPack FFI)**: `dblock_f32` max diff `1.487e-07`, `3/3` negative guards rejected, `1` GPU launches.
5. **AArch64 Qualification of Prior `tensor-metadata-interop-20261229` (`arm64_tensor_meta_qual/aarch64_receipt.json`)**:
   - Compiled `raf_tensor_meta.c` natively on Jetson ARM64 (`libraf_tensor_meta.so` SHA-256 `dda6cbd957087b30ca8f6141f433041cbb3cff31de59abc10acecf215aae7722`): **`10,055+` checks, `0` mismatches, `32` ABI offsets verified, `2/2` C negative mutants rejected (`wrong_shape.c`, `wrong_span.c`)**.

## Honest Scope Boundaries
- The AnTT proofs verify the `PTXModelV2` ISA semantics and the exact mathematical FFI admission predicates (`TensorInteropABI.antt`), while `librattle_ai_interop.so` enforces those predicates at runtime before invoking NVIDIA's `libcuda.so.1` driver (`cuLaunchKernel`). NVIDIA driver/firmware/hardware execution itself remains outside the AnTT trusted kernel.
- Binary ELF artifacts (`librattle_ai_interop.so`, compiled C++/Rust executables) are excluded from git; source files, AnTT proofs, SM87 PTX/CUBIN + SHA-256, and measured receipts are included and reproducible via the build commands in `qualification_report.json`.
