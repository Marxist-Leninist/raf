#!/bin/bash
# Copyright 2026 Rattle contributors
# SPDX-License-Identifier: Apache-2.0

# Compiles the kernels of kernels/, device/, programs/ and driver/ to PTX with `emit_ptx` (the last argument), and
# checks that the compiler or `emit_ptx` refuses the crates of refused/. CI has no GPU, so it doesn't run them: see
# gpu_check.sh and run_stack.sh, which do.
set -euo pipefail

rattle=$(realpath -s "$RATTLE")
here=$(realpath -s "$(dirname "$0")")
library=$here/../../library
emit_ptx=$(realpath -s "${@: -1}")
work=$1
mkdir -p "$work"
cd "$work"

options=(--library-crates core)
"$rattle" interface "${options[@]}" --crate-name core --output core.interface "$library/core/src/lib.rt"
"$rattle" codegen-interface "${options[@]}" --crate-name core --output core.codegen-interface "$library/core/src/lib.rt"
"$rattle" bodies "${options[@]}" --crate-name core --output core.bodies "$library/core/src/lib.rt"
options+=(--interface core.interface --codegen-interface core.codegen-interface)

"$rattle" interface "${options[@]}" --crate-name operations --output operations.interface "$here/operations/lib.rt"
"$rattle" codegen-interface "${options[@]}" --crate-name operations --output operations.codegen-interface \
    "$here/operations/lib.rt"
"$rattle" bodies "${options[@]}" --crate-name operations --output operations.bodies "$here/operations/lib.rt"
"$rattle" bodies "${options[@]}" --interface operations.interface --codegen-interface operations.codegen-interface \
    --crate-name kernels --lossy-casts kernels --output kernels.bodies "$here/kernels/lib.rt"

"$emit_ptx" --crate-name kernels --output kernels.ptx kernels.bodies operations.bodies core.bodies
"$emit_ptx" --crate-name kernels --output again.ptx kernels.bodies operations.bodies core.bodies
cmp kernels.ptx again.ptx

for kernel in vector_add parameters copies lossy_casts of_u8 of_i8 of_u16 of_i16 of_u32 of_i32 of_u64 of_i64 of_f32 \
    of_f64 of_control of_calls of_arrays fields block_sums atomics_u32 atomics_i32 atomics_u64 atomics_i64 \
    atomics_f32 atomics_f64 exchanges_u32 exchanges_i32 exchanges_u64 exchanges_i64 vec_aggregates mixed_aggregate \
    warp_shuffles f16_to_f32 dp4a fast_math; do
    grep -q "^\.visible \.entry $kernel(" kernels.ptx || { echo "no kernel $kernel"; exit 1; }
done
for crate in programs driver; do
    "$rattle" bodies "${options[@]}" --crate-name "$crate" --output "$crate.bodies" "$here/$crate/lib.rt"
    "$emit_ptx" --crate-name "$crate" --output "$crate.ptx" "$crate.bodies" core.bodies
done
for kernel in sha256 life sort_step sum_blocks add_totals matmul; do
    grep -q "^\.visible \.entry $kernel(" programs.ptx || { echo "no kernel $kernel"; exit 1; }
done
grep -q "add\.rn\.f32" kernels.ptx
grep -q "bar\.sync 0;" kernels.ptx
grep -q "^\.extern \.shared \.align 16 \.b8 rattle_shared\[\];" kernels.ptx
# Aligned 16-byte and 8-byte aggregates emit vector loads/stores and stay in registers (no `.local` spill).
vec_body=$(awk '/^\.visible \.entry vec_aggregates\(/{flag=1} flag{print} /^\}$/ && flag{exit}' kernels.ptx)
for pattern in 'ld\.v4\.u32' 'st\.v4\.u32' 'ld\.v2\.u64' 'st\.v2\.u64' 'ld\.v2\.u32' 'st\.v2\.u32' 'shl\.b64'; do
    grep -q "$pattern" <<< "$vec_body" || { echo "vec_aggregates: missing $pattern"; exit 1; }
done
if grep -q "\.local" <<< "$vec_body"; then
    echo "vec_aggregates: aligned aggregate spilled to local memory"
    exit 1
fi
# A 16-byte aligned aggregate mixing `f64` and `f32` keeps vectorized global copies and falls back to `.local`.
mixed_body=$(awk '/^\.visible \.entry mixed_aggregate\(/{flag=1} flag{print} /^\}$/ && flag{exit}' kernels.ptx)
for pattern in 'ld\.v2\.u64' 'st\.v2\.u64' '\.local'; do
    grep -q "$pattern" <<< "$mixed_body" || { echo "mixed_aggregate: missing $pattern"; exit 1; }
done
fields_body=$(awk '/^\.visible \.entry fields\(/{flag=1} flag{print} /^\}$/ && flag{exit}' kernels.ptx)
grep -qE '\[%rd[0-9]+\+8\]' <<< "$fields_body" || { echo "fields: missing folded immediate offset"; exit 1; }
grep -q "shfl\.sync\.down\.b32" kernels.ptx
grep -q "shfl\.sync\.bfly\.b32" kernels.ptx
grep -q "cvt\.f32\.f16" kernels.ptx
grep -q "dp4a\.s32\.s32" kernels.ptx
grep -q "dp4a\.u32\.s32" kernels.ptx
grep -q "rsqrt\.approx\.f32" kernels.ptx
grep -q "ex2\.approx\.f32" kernels.ptx

"$rattle" interface "${options[@]}" --crate-name gpu --output gpu.interface "$library/gpu/src/lib.rt"
"$rattle" codegen-interface "${options[@]}" --crate-name gpu --output gpu.codegen-interface "$library/gpu/src/lib.rt"
"$rattle" bodies "${options[@]}" --crate-name gpu --output gpu.bodies "$library/gpu/src/lib.rt"
with_gpu=("${options[@]}" --interface gpu.interface --codegen-interface gpu.codegen-interface)
"$rattle" bodies "${with_gpu[@]}" --crate-name device --output device.bodies "$here/device/lib.rt"
"$emit_ptx" --crate-name device --output device.ptx device.bodies gpu.bodies core.bodies
for kernel in vector_add saxpy; do
    grep -q "^\.visible \.entry $kernel(" device.ptx || { echo "no kernel $kernel"; exit 1; }
done
# The pointers of saxpy's slices are held in registers. In the thread's memory, a loop would reload them at each turn.
if grep -q "\.local" device.ptx; then
    echo "device.ptx: a struct is in the thread's memory"
    exit 1
fi

# The compiler itself refuses this one, before `emit_ptx`.
if "$rattle" bodies "${with_gpu[@]}" --crate-name host_pointer --output host_pointer.bodies \
    "$here/refused/host_pointer.rt" 2>host_pointer.err; then
    echo "host_pointer: a host's pointer became a DevicePtr"
    exit 1
fi
grep -q "has no visible field" host_pointer.err || { echo "host_pointer:"; cat host_pointer.err; exit 1; }

refused() {
    local name=$1 reason=$2
    "$rattle" bodies "${with_gpu[@]}" --crate-name "$name" --output "$name.bodies" "$here/refused/$name.rt"
    if "$emit_ptx" --crate-name "$name" --output "$name.ptx" "$name.bodies" gpu.bodies core.bodies 2>"$name.err"; then
        echo "$name: emit_ptx accepted it"
        exit 1
    fi
    grep -q "$reason" "$name.err" || { echo "$name:"; cat "$name.err"; exit 1; }
    [[ ! -e $name.ptx ]]
}

refused result "returns a value"
refused recursion "calls itself"
refused foreign "has no body for a GPU"
refused wide "128-bit"
refused nothing "has no kernel"
refused builtin "with types other than its own"
refused dp4a_types "with types other than its own"
refused win64 "extern \"win64\""
refused twice "two kernels have this name"
refused dynamic 'a function pointer or a `dyn`'
refused indirect 'a function pointer or a `dyn`'
refused host_static "uses a static"
refused thread_local "uses a static"
refused assert "it may panic"
refused panic_in_call "it may panic"
refused unwrap "it may panic"
refused overflow "it may panic"

# The heap and the operating system are in `std` and the crates under it.
libraries=core,os,access,heap,global,alloc,std
with_std=(--library-crates "$libraries" --interface core.interface --codegen-interface core.codegen-interface)
linked=(core.bodies)
for crate in os access heap global alloc std; do
    for step in interface codegen-interface bodies; do
        "$rattle" "$step" "${with_std[@]}" --crate-name "$crate" --output "$crate.$step" "$library/$crate/src/lib.rt"
    done
    with_std+=(--interface "$crate.interface" --codegen-interface "$crate.codegen-interface")
    linked=("$crate.bodies" "${linked[@]}")
done

refused_with_std() {
    local name=$1 reason=$2
    "$rattle" bodies "${with_std[@]}" --crate-name "$name" --output "$name.bodies" "$here/refused/$name.rt"
    if "$emit_ptx" --crate-name "$name" --output "$name.ptx" "$name.bodies" "${linked[@]}" 2>"$name.err"; then
        echo "$name: emit_ptx accepted it"
        exit 1
    fi
    grep -q "$reason" "$name.err" || { echo "$name:"; cat "$name.err"; exit 1; }
    [[ ! -e $name.ptx ]]
}

refused_with_std allocation "has no body for a GPU"
refused_with_std output "uses a static"

# FP16/BF16 target gating and Jetson AGX Orin (sm_87) builtins.
"$rattle" bodies "${options[@]}" --crate-name narrow --output narrow.bodies "$here/kernels/narrow.rt"
if "$emit_ptx" --crate-name narrow --output narrow.ptx --target sm_70 narrow.bodies core.bodies 2>narrow.err; then
    echo "narrow: emit_ptx accepted BF16 on sm_70"
    exit 1
fi
grep -q "BF16 requires sm_80 or newer" narrow.err
[[ ! -e narrow.ptx ]]

"$emit_ptx" --crate-name narrow --output narrow.ptx --target sm_80 narrow.bodies core.bodies
grep -q '^\.target sm_80$' narrow.ptx
grep -q 'fma\.rn\.bf16' narrow.ptx

"$emit_ptx" --crate-name narrow --output orin.ptx --target sm_87 narrow.bodies core.bodies
grep -q '^\.target sm_87$' orin.ptx
[[ $(grep -c 'fma\.rn\.bf16' orin.ptx) -eq 4 ]]
! awk '/^\.visible \.entry native_/,/^\}/' orin.ptx | grep -q '\.f32'
# Both spellings must lower in one kernel, with separate half-register banks.
awk '/^\.visible \.entry both_f16_conversions\(/,/^\}/' orin.ptx > both_f16.ptx
grep -q '\.reg \.b16 %h<3>;' both_f16.ptx
grep -q '\.reg \.b16 %rh<' both_f16.ptx
grep -q 'cvt\.f32\.f16 .*%h0;' both_f16.ptx
grep -q 'cvt\.f32\.f16 .*%rh[0-9]*;' both_f16.ptx

"$emit_ptx" --crate-name narrow --output hopper.ptx --target sm_90 narrow.bodies core.bodies
grep -q '^\.target sm_90$' hopper.ptx
grep -q 'add\.rn\.bf16' hopper.ptx

"$rattle" bodies "${options[@]}" --crate-name jetson_sm87 --output jetson_sm87.bodies "$here/kernels/jetson_sm87.rt"
"$emit_ptx" --crate-name jetson_sm87 --output jetson_sm87.ptx --target sm_87 jetson_sm87.bodies core.bodies
grep -q '^\.target sm_87$' jetson_sm87.ptx
grep -q 'fma\.rn\.f32' jetson_sm87.ptx
grep -q 'div\.rn\.f32' jetson_sm87.ptx
grep -q 'ld\.global\.nc\.f32' jetson_sm87.ptx
grep -q 'ld\.global\.nc\.u8' jetson_sm87.ptx
grep -q 'ld\.global\.nc\.u16' jetson_sm87.ptx
grep -q 'ld\.global\.nc\.u32' jetson_sm87.ptx
grep -q 'ld\.global\.nc\.u64' jetson_sm87.ptx
grep -q 'prmt\.b32' jetson_sm87.ptx
grep -q 'fma\.rn\.bf16' jetson_sm87.ptx
grep -q 'rsqrt\.approx\.f32' jetson_sm87.ptx
grep -q 'ex2\.approx\.f32' jetson_sm87.ptx
grep -q 'min\.f32' jetson_sm87.ptx
grep -q 'max\.f32' jetson_sm87.ptx

# Orin is an Ampere GPU. Test the actual training kernel, including the packed store.
"$rattle" bodies "${options[@]}" --crate-name jetson --output jetson.bodies \
    "$here/../../examples/jetson/src/lib.rt"
jetson=(--crate-name jetson --output jetson.ptx jetson.bodies core.bodies)
"$emit_ptx" --print target-list | grep -Fxq sm_87
for target in sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" "${jetson[@]}"
    grep -Fxq ".target $target" jetson.ptx
    grep -Fq 'cvt.rn.bf16x2.f32 ' jetson.ptx
done
for target in sm_70 sm_75; do
    cp kernels.ptx jetson.ptx
    if "$emit_ptx" --target "$target" "${jetson[@]}" 2>jetson.err; then
        echo "packed BF16 on $target"
        exit 1
    fi
    grep -Fq 'packed BF16 requires sm_80' jetson.err
    [[ ! -e jetson.ptx ]]
done

"$rattle" bodies "${options[@]}" --crate-name bad_pack --output bad_pack.bodies "$here/refused/bad_pack.rt"
if "$emit_ptx" --target sm_87 --crate-name bad_pack --output bad_pack.ptx bad_pack.bodies core.bodies 2>pack.err; then
    echo 'bad pack signature accepted'
    exit 1
fi
grep -q 'with types other than its own' pack.err
[[ ! -e bad_pack.ptx ]]

"$rattle" bodies "${options[@]}" --crate-name bad_clamp --output bad_clamp.bodies "$here/refused/bad_clamp.rt"
if "$emit_ptx" --target sm_87 --crate-name bad_clamp --output bad_clamp.ptx bad_clamp.bodies core.bodies 2>clamp.err; then
    echo 'bad clamp signature accepted'
    exit 1
fi
grep -q 'with types other than its own' clamp.err
[[ ! -e bad_clamp.ptx ]]

# Recurrent looped-transformer LoopGain kernels (hardware NaN-sanitizing clamp + packed bf16x2 + monotonic hinge).
"$rattle" bodies "${options[@]}" --crate-name jetson_loopgain --output jetson_loopgain.bodies \
    "$here/../../examples/jetson_loopgain/src/lib.rt"
loopgain=(--crate-name jetson_loopgain --output jetson_loopgain.ptx jetson_loopgain.bodies core.bodies)
for target in sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" "${loopgain[@]}"
    grep -Fxq ".target $target" jetson_loopgain.ptx
    grep -Fq 'cvt.rn.bf16x2.f32 ' jetson_loopgain.ptx
    grep -Fq 'max.f32 ' jetson_loopgain.ptx
    grep -Fq 'min.f32 ' jetson_loopgain.ptx
    if [[ "$target" == sm_87 ]]; then
        cmp "$here/../../examples/jetson_loopgain/sm_87.ptx" jetson_loopgain.ptx
    fi
done
for target in sm_70 sm_75; do
    cp kernels.ptx jetson_loopgain.ptx
    if "$emit_ptx" --target "$target" "${loopgain[@]}" 2>loopgain.err; then
        echo "jetson_loopgain packed BF16 on $target"
        exit 1
    fi
    grep -Fq 'BF16 requires sm_80' loopgain.err
    [[ ! -e jetson_loopgain.ptx ]]
done

# Recurrent loop-gate math and anti-loop-collapse builtins (sm_75+ tanh/sigmoid/loop_gate/log-barrier).
"$rattle" bodies "${options[@]}" --crate-name loopgate_sm75 --output loopgate_sm75.bodies "$here/kernels/loopgate_sm75.rt"
for target in sm_75 sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" --crate-name loopgate_sm75 --output loopgate_probe.ptx loopgate_sm75.bodies core.bodies
    grep -Fxq ".target $target" loopgate_probe.ptx
    grep -Fq 'tanh.approx.f32 ' loopgate_probe.ptx
    grep -Fq 'ex2.approx.f32 ' loopgate_probe.ptx
    grep -Fq 'lg2.approx.f32 ' loopgate_probe.ptx
done
cp kernels.ptx loopgate_probe.ptx
if "$emit_ptx" --target sm_70 --crate-name loopgate_sm75 --output loopgate_probe.ptx loopgate_sm75.bodies core.bodies 2>loopgate_sm70.err; then
    echo 'tanh.approx.f32 accepted on sm_70'
    exit 1
fi
grep -Fq 'tanh.approx.f32 requires sm_75 or newer' loopgate_sm70.err
[[ ! -e loopgate_probe.ptx ]]

for bad in bad_loop_gate bad_tanh bad_elr_beta; do
    "$rattle" bodies "${options[@]}" --crate-name "$bad" --output "${bad}.bodies" "$here/refused/${bad}.rt"
    if "$emit_ptx" --target sm_87 --crate-name "$bad" --output "${bad}.ptx" "${bad}.bodies" core.bodies 2>"${bad}.err"; then
        echo "$bad signature accepted"
        exit 1
    fi
    grep -q 'with types other than its own' "${bad}.err"
    [[ ! -e "${bad}.ptx" ]]
done

"$rattle" bodies "${options[@]}" --crate-name jetson_loopgate_math --output jetson_loopgate_math.bodies \
    "$here/../../examples/jetson_loopgate_math/src/lib.rt"
for target in sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" --crate-name jetson_loopgate_math --output jetson_loopgate_math.ptx jetson_loopgate_math.bodies core.bodies
    grep -Fxq ".target $target" jetson_loopgate_math.ptx
    grep -Fq 'tanh.approx.f32 ' jetson_loopgate_math.ptx
    grep -Fq 'cvt.rn.bf16x2.f32 ' jetson_loopgate_math.ptx
    if [[ "$target" == sm_87 ]]; then
        cmp "$here/../../examples/jetson_loopgate_math/sm_87.ptx" jetson_loopgate_math.ptx
    fi
done

"$rattle" bodies "${options[@]}" --crate-name jetson_loopgate_math_sm75 --output jetson_loopgate_math_sm75.bodies \
    "$here/../../examples/jetson_loopgate_math/src/sm75.rt"
"$emit_ptx" --target sm_75 --crate-name jetson_loopgate_math_sm75 --output jetson_loopgate_math_sm75.ptx jetson_loopgate_math_sm75.bodies core.bodies
cmp "$here/../../examples/jetson_loopgate_math/sm_75.ptx" jetson_loopgate_math_sm75.ptx

# Binary Transformer + Binary Looped Dory 4B 2.0 builtins (sm_70+ bipolar_sign/relu2/ste_clip/symlog4_step, sm_75+ binary_dory_elr).
"$rattle" bodies "${options[@]}" --crate-name binary_dory_sm75 --output binary_dory_sm75.bodies "$here/kernels/binary_dory_sm75.rt"
for target in sm_75 sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" --crate-name binary_dory_sm75 --output binary_dory_probe.ptx binary_dory_sm75.bodies core.bodies
    grep -Fxq ".target $target" binary_dory_probe.ptx
    grep -Fq 'setp.ge.f32 ' binary_dory_probe.ptx
    grep -Fq 'selp.f32 ' binary_dory_probe.ptx
    grep -Fq 'abs.f32 ' binary_dory_probe.ptx
    grep -Fq 'tanh.approx.f32 ' binary_dory_probe.ptx
done
cp kernels.ptx binary_dory_probe.ptx
if "$emit_ptx" --target sm_70 --crate-name binary_dory_sm75 --output binary_dory_probe.ptx binary_dory_sm75.bodies core.bodies 2>binary_dory_sm70.err; then
    echo 'binary_dory_elr accepted on sm_70'
    exit 1
fi
grep -Fq 'tanh.approx.f32 requires sm_75 or newer' binary_dory_sm70.err
[[ ! -e binary_dory_probe.ptx ]]

for bad in bad_binary_dory_elr bad_symlog4_step; do
    "$rattle" bodies "${options[@]}" --crate-name "$bad" --output "${bad}.bodies" "$here/refused/${bad}.rt"
    if "$emit_ptx" --target sm_87 --crate-name "$bad" --output "${bad}.ptx" "${bad}.bodies" core.bodies 2>"${bad}.err"; then
        echo "$bad signature accepted"
        exit 1
    fi
    grep -q 'with types other than its own' "${bad}.err"
    [[ ! -e "${bad}.ptx" ]]
done

"$rattle" bodies "${options[@]}" --crate-name binary_dory_math --output binary_dory_math.bodies \
    "$here/../../examples/binary_dory_math/src/lib.rt"
for target in sm_80 sm_87 sm_90; do
    "$emit_ptx" --target "$target" --crate-name binary_dory_math --output binary_dory_math.ptx binary_dory_math.bodies core.bodies
    grep -Fxq ".target $target" binary_dory_math.ptx
    grep -Fq 'tanh.approx.f32 ' binary_dory_math.ptx
    grep -Fq 'cvt.rn.bf16x2.f32 ' binary_dory_math.ptx
    if [[ "$target" == sm_87 ]]; then
        cmp "$here/../../examples/binary_dory_math/sm_87.ptx" binary_dory_math.ptx
    fi
done

"$rattle" bodies "${options[@]}" --crate-name binary_dory_math_sm75 --output binary_dory_math_sm75.bodies \
    "$here/../../examples/binary_dory_math/src/sm75.rt"
"$emit_ptx" --target sm_75 --crate-name binary_dory_math_sm75 --output binary_dory_math_sm75.ptx binary_dory_math_sm75.bodies core.bodies
cmp "$here/../../examples/binary_dory_math/sm_75.ptx" binary_dory_math_sm75.ptx
