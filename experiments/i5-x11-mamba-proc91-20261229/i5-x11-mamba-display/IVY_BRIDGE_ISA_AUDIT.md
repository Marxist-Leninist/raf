# Physical i5 (Intel Core i5-3330, Ivy Bridge) `x86-64-v2` ISA Audit & Qualification Report

## 1. Physical Hardware Profile (`home-5c6180db46842fc59dcfd357`)
- **CPU**: `Intel(R) Core(TM) i5-3330 CPU @ 3.00GHz` (Ivy Bridge, 2012)
- **OS**: Debian 12 (`Linux 6.1.0-59-amd64`, `GLIBC 2.36`)
- **Supported SIMD/Bit Extensions**: `sse`, `sse2`, `ssse3`, `sse4_1`, `sse4_2`, `popcnt`, `avx`, `f16c`, `aes`, `rdrand`, `fsgsbase`, `erms`
- **MISSING `x86-64-v3` Extensions (cause `SIGILL` or silent wrong semantics)**:
  - **NO `avx2`** (`vpbroadcastq`, `vpbroadcastb`, `vpcmpeq*`, `vpmovmskb`, `vpaddq`, `vpsadbw`, `vpsubb`, `vpmaxub`, `vextracti128`, `vinserti128`) -> **`SIGILL`!**
  - **NO `bmi1`** (`tzcnt`, `andn`, `bextr`, `blsi`, `blsmsk`, `blsr`) -> **`tzcnt` silently executes as `bsf` on Ivy Bridge (WRONG result on input `0`!)**
  - **NO `bmi2`** (`mulx`, `bzhi`, `pdep`, `pext`, `rorx`, `sarx`, `shlx`, `shrx`) -> **`SIGILL`!**
  - **NO `abm`/`lzcnt`** (`lzcnt`) -> **`lzcnt` silently executes as `bsr` on Ivy Bridge (WRONG result on ALL non-zero inputs!)**
  - **NO `fma`** (`vfmadd*`, `vfmsub*`) -> **`SIGILL`!**

## 2. Exact `objdump -d` Audit of Stock Rattle Preview 4 Whole-Program Proved ELFs
Even on a minimal whole-program-proved Pure-Rattle binary (`cargo-rattle prove --offline --no-cache`), Rattle Preview 4 targets `x86-64-v3` and emits **15 distinct functions** containing `x86-64-v3` instructions (not just `rattle_fill`!):

| Function in Proved ELF | Emitted `x86-64-v3` Instructions | Ivy Bridge Impact |
| :--- | :--- | :--- |
| `rattle_fill` (`codegen/baseline/src/memory/routines.rt`) | `vpbroadcastq`, `vmovups ymm`, `vzeroupper` | **`SIGILL`** at startup |
| `rattle_compare` (`codegen/baseline/src/memory/routines.rt`) | `vpcmpeqq ymm`, `tzcnt`, `vmovmskpd` | **`SIGILL`** + wrong `tzcnt(0)` |
| `core::cmp::scalars::impl-Searched-for-u8::has` | `vpbroadcastb`, `vpcmpeqb ymm`, `vpmovmskb ymm` | **`SIGILL`** |
| `core::str::chars::impl-Chars::count` | `vpaddq`, `vpcmpeqb`, `vpmaxub`, `vpmovmskb`, `vpsadbw`, `vpsrlw`, `vpsubb`, `vextracti128`, `vinserti128` | **`SIGILL`** |
| `std::third_party::digits::decimal::spell` | `mulx` (BMI2) | **`SIGILL`** |
| `core::panicking::{abort_bounds,abort_bytes_at,Location::text}` | `mulx` (BMI2) | **`SIGILL`** |
| `codegen/baseline/src/{long.rt,number/cast.rt}` & `optimizing/x86/select/src/ints/{arith.rt,bits.rt}` | `tzcnt`, `lzcnt` | **Silent miscompilation** (`bsf`/`bsr`) |
| `optimizing/x86/select/src/vectors/float.rt` | `vfmadd*` (FMA) | **`SIGILL`** |

## 3. Honest Proof & Deployment Boundary
1. **Whole-Program Rattle Verdict (`x86-64-v3`)**:
   - `i5-x11-mamba-display/target/prove/bin/i5_x11_mamba_display` is proved whole-program by `cargo-rattle prove --offline --no-cache` (`#![dialect(Rattle)]`, `0` unsafe, `0` axioms, `0 --unproved`, `0` subprocesses) and verified on `geth` (`x86-64-v3`).
2. **Physical i5 Native Executable (`x86-64-v2`, `0` v3/AVX2/BMI/FMA/LZCNT/TZCNT)**:
   - Mechanically generated from the **exact same proved `.rt` source files** via `scripts/rt_to_rust_v2.py` (stripping ONLY Rattle-specific contract attributes `#![targets(..)]`, `#[total]`, `#[partial]`, `#[unconfined]`, `#[derive(Drop)]`, `requires {..}`, `ensures {..}`, `ghost {..}` — zero logic edits!) and compiled with `rustc --target=x86_64-unknown-linux-musl -C target-cpu=x86-64-v2 -C target-feature=-avx,-avx2,-bmi1,-bmi2,-fma,-lzcnt -C link-arg=-static`.
   - Independently audited with `objdump -d` (`0` forbidden `x86-64-v3` instructions across the entire binary), verified bit-identical to both Python Q8 and the `x86-64-v3` Rattle-proved binary across all 32 ID+OOD parity vectors, and executed live on physical i5 against `/tmp/.X11-unix/X0` with exit 0 and zero `SIGILL`.
   - **Honest disclaimer**: The `x86-64-v2` static musl binary runs the exact proved `.rt` algorithm natively on Ivy Bridge today, but Rattle's compiler-level machine-code refinement theorem (`x86-model/UserConfig.antt`) currently proves only the `x86-64-v3` target; a full RAF verified `x86-64-v2` target requires replacing all 8 compiler/stdlib sites above plus a dedicated `LegacyUserConfig` refinement proof (aligning with Dot's `experiments/i5-display-hybrid-legacy-20261229/legacy-runtime/`).
