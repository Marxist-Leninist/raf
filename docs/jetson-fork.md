# Jetson and GPU additions to the fork

The following entries described files added after the upstream base. The repository change list records edits to files already present upstream. This page preserves the original reasons for the additions.

The training experiment previously kept at `experiments/rattle-jetson-sm87-train-v3-muonclip` lives in [the v3 training example](../rattle/examples/jetson_training_v3/README.md). It is an unchanged historical snapshot. The [Jetson kernels](../rattle/examples/jetson/README.md), [LoopGain example](../rattle/examples/jetson_loopgain/README.md) and [recurrent training checks](../rattle/examples/recurrent_training/README.md) provide the current cross-fork examples.

## Original entries

- `ptx-model/antt/src/Lib.antt`
  Export PTXModel.JetsonSM87 formal proof module
- `rattle/compiler/backend/ptx/src/builtins.rt`
  Add FP16/BF16 (fma.rn.bf16 on sm_80/sm_87), SM87/Jetson builtins (fma_rn_f32, div_rn_f32, prmt_b32, f32 bitcasts, ld_global_nc_*), SFU, and warp shuffles
- `rattle/compiler/backend/ptx/src/kernel.rt`
  Declare .reg .b16 %h<3> when FP16/BF16 builtins are used
- `rattle/compiler/backend/ptx/src/kernels.rt`
  Add Target enum including sm_87 (Jetson AGX Orin) and dynamic .target header
- `rattle/compiler/backend/ptx/src/lib.rt`
  Export Target (sm_70/sm_75/sm_80/sm_87/sm_90) from ptx backend
- `rattle/compiler/backend/ptx/src/module.rt`
  Carry PTX Target on Module for architecture-gated builtins
- `rattle/compiler/cli/emit_ptx/src/main.rt`
  Add --target sm_70|sm_75|sm_80|sm_87|sm_90 and --print target-list to emit_ptx
- `rattle/tests/ptx/build_check.sh`
  Verify emit_ptx --target sm_87 BF16 expansion and Jetson SM87 builtins
- `stack/cargo-rattle/cargo-rattle`
  Add unified `cargo rattle ptx` subcommand with --target sm_70|sm_75|sm_80|sm_87|sm_90 and optional --cubin via ptxas (parity with Marxist-Leninist/rattle)
- `stack/cargo-rattle/tests/test_libc_image.py`
  Add unit tests for `cargo rattle ptx --target sm_75` and `--target sm_87 --cubin`
- `stack/gpu/README.md`
  Document Jetson AGX Orin sm_87 support, unified memory, and load_cubin
- `stack/gpu/src/cublas.rs`
  Add Linux/Jetson CUDA toolkit libcublas.so.{13,12} fallback paths
- `stack/gpu/src/driver.rs`
  Add Tegra/Jetson L4T libcuda.so.1 fallback paths, cuDeviceGetAttribute, and optional cuMemAllocManaged
- `stack/gpu/src/lib.rs`
  Add compute_capability, ptx_target, is_integrated, supports_managed_memory, and ELF-checked load_cubin
- `stack/gpu/src/memory.rs`
  Add Managed<T> zero-copy CUDA unified memory support for Jetson Orin
- `stack/gpu/src/tests.rs`
  Add live compute-capability, zero-copy managed memory, and precompiled sm_87 CUBIN tests
