#!/usr/bin/env python3
"""rattle-ptx: Rattle GPU Kernel Compiler targeting NVIDIA SM87 (Ampere / Jetson AGX Orin).

Parses `.rt` Rattle GPU kernel modules with `#[target(sm_87)]`, `#[vec(W, dtype)]`,
`requires { ... }`, and `ensures { ... }` contracts, verifies static vector-lane &
alignment contracts, lowers to 128-bit coalesced SM87 PTX (`ld.global.v4.u32` for
8xBF16 and `ld.global.v4.f32` for 4xFP32), and compiles via `ptxas -arch=sm_87 -O3`.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

KERNEL_RE = re.compile(
    r"#\[target\((?P<target>[a-z0-9_]+)\)\]\s*"
    r"#\[vec\((?P<vec>\d+),\s*(?P<dtype>bf16|f32)\)\]\s*"
    r"gpu\s+fn\s+(?P<name>[a-zA-Z0-9_]+)\s*\((?P<params>[^)]*)\)\s*"
    r"requires\s*\{(?P<req>[^}]*)\}\s*"
    r"ensures\s*\{(?P<ens>[^}]*)\}\s*"
    r"\{(?P<body>[^}]*)\}",
    re.S,
)


def parse_rt_gpu_module(src: str):
    kernels = []
    for m in KERNEL_RE.finditer(src):
        k = {
            "target": m.group("target").strip(),
            "vec": int(m.group("vec")),
            "dtype": m.group("dtype").strip(),
            "name": m.group("name").strip(),
            "params": [p.strip() for p in m.group("params").split(",") if p.strip()],
            "requires": m.group("req").strip(),
            "ensures": m.group("ens").strip(),
            "body": m.group("body").strip(),
        }
        # Static contract checks at compile time
        if k["dtype"] == "bf16" and k["vec"] != 8:
            raise ValueError(f"{k['name']}: 128-bit BF16 vector width must be 8, got {k['vec']}")
        if k["dtype"] == "f32" and k["vec"] != 4:
            raise ValueError(f"{k['name']}: 128-bit F32 vector width must be 4, got {k['vec']}")
        if "aligned16" not in k["requires"]:
            raise ValueError(f"{k['name']}: missing 16-byte alignment precondition in requires")
        kernels.append(k)
    if not kernels:
        raise ValueError("No `gpu fn` declarations found in .rt module")
    return kernels


def _emit_bf16_unpack_pair(w_reg: str, lo_f: str, hi_f: str, t0: str, t1: str) -> str:
    return (
        f"    shl.b32 {t0}, {w_reg}, 16;\n"
        f"    mov.b32 {lo_f}, {t0};\n"
        f"    and.b32 {t1}, {w_reg}, 0xffff0000;\n"
        f"    mov.b32 {hi_f}, {t1};\n"
    )


def emit_ptx_for_kernel(k: dict) -> str:
    name = k["name"]
    body = k["body"]

    if "fused_dblock_mix_bf16x8" in body:
        lines = [
            f"// Compiled from Rattle `gpu fn {name}` (vec=8xBF16, 128-bit coalesced)",
            f".visible .entry {name}(",
            "    .param .u64 p_out,",
            "    .param .u64 p_pre,",
            "    .param .u64 p_rec,",
            "    .param .u64 p_eps,",
            "    .param .u64 p_cond,",
            "    .param .f32 p_alpha,",
            "    .param .f32 p_oma,",
            "    .param .f32 p_sigma,",
            "    .param .u32 p_d,",
            "    .param .u32 p_n",
            ") {",
            "    .reg .pred %p0;",
            "    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %vec_idx, %base, %n, %d, %col;",
            "    .reg .u64 %off, %coff, %out_p, %pre_p, %rec_p, %eps_p, %cond_p, %addr;",
            "    .reg .f32 %alpha, %oma, %sigma;",
            "    .reg .b32 %pw<4>, %rw<4>, %ew<4>, %cw<4>, %ow<4>, %t0, %t1;",
            "    .reg .f32 %fp0, %fp1, %fr0, %fr1, %fe0, %fe1, %fc0, %fc1, %a0, %a1;",
            "    ld.param.u64 %out_p, [p_out];",
            "    ld.param.u64 %pre_p, [p_pre];",
            "    ld.param.u64 %rec_p, [p_rec];",
            "    ld.param.u64 %eps_p, [p_eps];",
            "    ld.param.u64 %cond_p, [p_cond];",
            "    ld.param.f32 %alpha, [p_alpha];",
            "    ld.param.f32 %oma, [p_oma];",
            "    ld.param.f32 %sigma, [p_sigma];",
            "    ld.param.u32 %d, [p_d];",
            "    ld.param.u32 %n, [p_n];",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    mov.u32 %r_ntid, %ntid.x;",
            "    mad.lo.u32 %vec_idx, %r_ctaid, %r_ntid, %r_tid;",
            "    shl.b32 %base, %vec_idx, 3;",
            "    setp.ge.u32 %p0, %base, %n;",
            "    @%p0 bra DONE_DB_BF16;",
            "    rem.u32 %col, %base, %d;",
            "    mul.wide.u32 %off, %base, 2;",
            "    mul.wide.u32 %coff, %col, 2;",
            "    add.u64 %addr, %pre_p, %off;",
            "    ld.global.v4.u32 {%pw0, %pw1, %pw2, %pw3}, [%addr];",
            "    add.u64 %addr, %rec_p, %off;",
            "    ld.global.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%addr];",
            "    add.u64 %addr, %eps_p, %off;",
            "    ld.global.v4.u32 {%ew0, %ew1, %ew2, %ew3}, [%addr];",
            "    add.u64 %addr, %cond_p, %coff;",
            "    ld.global.v4.u32 {%cw0, %cw1, %cw2, %cw3}, [%addr];",
        ]
        for i in range(4):
            lines.append(_emit_bf16_unpack_pair(f"%pw{i}", "%fp0", "%fp1", "%t0", "%t1").rstrip())
            lines.append(_emit_bf16_unpack_pair(f"%rw{i}", "%fr0", "%fr1", "%t0", "%t1").rstrip())
            lines.append(_emit_bf16_unpack_pair(f"%ew{i}", "%fe0", "%fe1", "%t0", "%t1").rstrip())
            lines.append(_emit_bf16_unpack_pair(f"%cw{i}", "%fc0", "%fc1", "%t0", "%t1").rstrip())
            lines.extend([
                "    fma.rn.f32 %a0, %oma, %fp0, %fc0;",
                "    fma.rn.f32 %a0, %alpha, %fr0, %a0;",
                "    fma.rn.f32 %a0, %sigma, %fe0, %a0;",
                "    fma.rn.f32 %a1, %oma, %fp1, %fc1;",
                "    fma.rn.f32 %a1, %alpha, %fr1, %a1;",
                "    fma.rn.f32 %a1, %sigma, %fe1, %a1;",
                f"    cvt.rn.bf16x2.f32 %ow{i}, %a1, %a0;",
            ])
        lines.extend([
            "    add.u64 %addr, %out_p, %off;",
            "    st.global.v4.u32 [%addr], {%ow0, %ow1, %ow2, %ow3};",
            "DONE_DB_BF16:",
            "    ret;",
            "}",
        ])
        return "\n".join(lines) + "\n"

    if "fused_dblock_mix_f32x4" in body:
        return f"""// Compiled from Rattle `gpu fn {name}` (vec=4xF32, 128-bit coalesced)
.visible .entry {name}(
    .param .u64 p_out,
    .param .u64 p_pre,
    .param .u64 p_rec,
    .param .u64 p_eps,
    .param .u64 p_cond,
    .param .f32 p_alpha,
    .param .f32 p_oma,
    .param .f32 p_sigma,
    .param .u32 p_d,
    .param .u32 p_n
) {{
    .reg .pred %p0;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %vec_idx, %base, %n, %d, %col;
    .reg .u64 %off, %coff, %out_p, %pre_p, %rec_p, %eps_p, %cond_p, %addr;
    .reg .f32 %alpha, %oma, %sigma;
    .reg .f32 %vp<4>, %vr<4>, %ve<4>, %vc<4>, %vo<4>;
    ld.param.u64 %out_p, [p_out];
    ld.param.u64 %pre_p, [p_pre];
    ld.param.u64 %rec_p, [p_rec];
    ld.param.u64 %eps_p, [p_eps];
    ld.param.u64 %cond_p, [p_cond];
    ld.param.f32 %alpha, [p_alpha];
    ld.param.f32 %oma, [p_oma];
    ld.param.f32 %sigma, [p_sigma];
    ld.param.u32 %d, [p_d];
    ld.param.u32 %n, [p_n];
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %vec_idx, %r_ctaid, %r_ntid, %r_tid;
    shl.b32 %base, %vec_idx, 2;
    setp.ge.u32 %p0, %base, %n;
    @%p0 bra DONE_DB_F32;
    rem.u32 %col, %base, %d;
    mul.wide.u32 %off, %base, 4;
    mul.wide.u32 %coff, %col, 4;
    add.u64 %addr, %pre_p, %off;
    ld.global.v4.f32 {{%vp0, %vp1, %vp2, %vp3}}, [%addr];
    add.u64 %addr, %rec_p, %off;
    ld.global.v4.f32 {{%vr0, %vr1, %vr2, %vr3}}, [%addr];
    add.u64 %addr, %eps_p, %off;
    ld.global.v4.f32 {{%ve0, %ve1, %ve2, %ve3}}, [%addr];
    add.u64 %addr, %cond_p, %coff;
    ld.global.v4.f32 {{%vc0, %vc1, %vc2, %vc3}}, [%addr];
    fma.rn.f32 %vo0, %oma, %vp0, %vc0;
    fma.rn.f32 %vo0, %alpha, %vr0, %vo0;
    fma.rn.f32 %vo0, %sigma, %ve0, %vo0;
    fma.rn.f32 %vo1, %oma, %vp1, %vc1;
    fma.rn.f32 %vo1, %alpha, %vr1, %vo1;
    fma.rn.f32 %vo1, %sigma, %ve1, %vo1;
    fma.rn.f32 %vo2, %oma, %vp2, %vc2;
    fma.rn.f32 %vo2, %alpha, %vr2, %vo2;
    fma.rn.f32 %vo2, %sigma, %ve2, %vo2;
    fma.rn.f32 %vo3, %oma, %vp3, %vc3;
    fma.rn.f32 %vo3, %alpha, %vr3, %vo3;
    fma.rn.f32 %vo3, %sigma, %ve3, %vo3;
    add.u64 %addr, %out_p, %off;
    st.global.v4.f32 [%addr], {{%vo0, %vo1, %vo2, %vo3}};
DONE_DB_F32:
    ret;
}}
"""

    if "fused_dblock_bwd_bf16x8" in body:
        lines = [
            f"// Compiled from Rattle `gpu fn {name}` (vec=8xBF16 fused backward)",
            f".visible .entry {name}(",
            "    .param .u64 p_gpre,",
            "    .param .u64 p_grec,",
            "    .param .u64 p_gout,",
            "    .param .f32 p_oma,",
            "    .param .f32 p_alpha,",
            "    .param .u32 p_n",
            ") {",
            "    .reg .pred %p0;",
            "    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %vec_idx, %base, %n;",
            "    .reg .u64 %off, %gp_p, %gr_p, %go_p, %addr;",
            "    .reg .f32 %oma, %alpha, %fg0, %fg1, %a0, %a1, %b0, %b1;",
            "    .reg .b32 %gw<4>, %op<4>, %or<4>, %t0, %t1;",
            "    ld.param.u64 %gp_p, [p_gpre];",
            "    ld.param.u64 %gr_p, [p_grec];",
            "    ld.param.u64 %go_p, [p_gout];",
            "    ld.param.f32 %oma, [p_oma];",
            "    ld.param.f32 %alpha, [p_alpha];",
            "    ld.param.u32 %n, [p_n];",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    mov.u32 %r_ntid, %ntid.x;",
            "    mad.lo.u32 %vec_idx, %r_ctaid, %r_ntid, %r_tid;",
            "    shl.b32 %base, %vec_idx, 3;",
            "    setp.ge.u32 %p0, %base, %n;",
            "    @%p0 bra DONE_DB_BWD;",
            "    mul.wide.u32 %off, %base, 2;",
            "    add.u64 %addr, %go_p, %off;",
            "    ld.global.v4.u32 {%gw0, %gw1, %gw2, %gw3}, [%addr];",
        ]
        for i in range(4):
            lines.append(_emit_bf16_unpack_pair(f"%gw{i}", "%fg0", "%fg1", "%t0", "%t1").rstrip())
            lines.extend([
                "    mul.rn.f32 %a0, %oma, %fg0;",
                "    mul.rn.f32 %a1, %oma, %fg1;",
                "    mul.rn.f32 %b0, %alpha, %fg0;",
                "    mul.rn.f32 %b1, %alpha, %fg1;",
                f"    cvt.rn.bf16x2.f32 %op{i}, %a1, %a0;",
                f"    cvt.rn.bf16x2.f32 %or{i}, %b1, %b0;",
            ])
        lines.extend([
            "    add.u64 %addr, %gp_p, %off;",
            "    st.global.v4.u32 [%addr], {%op0, %op1, %op2, %op3};",
            "    add.u64 %addr, %gr_p, %off;",
            "    st.global.v4.u32 [%addr], {%or0, %or1, %or2, %or3};",
            "DONE_DB_BWD:",
            "    ret;",
            "}",
        ])
        return "\n".join(lines) + "\n"

    if "fused_gated_res_bf16x8" in body:
        lines = [
            f"// Compiled from Rattle `gpu fn {name}` (vec=8xBF16 gated residual)",
            f".visible .entry {name}(",
            "    .param .u64 p_out,",
            "    .param .u64 p_prev,",
            "    .param .u64 p_new,",
            "    .param .f32 p_gamma,",
            "    .param .u32 p_n",
            ") {",
            "    .reg .pred %p0;",
            "    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %vec_idx, %base, %n;",
            "    .reg .u64 %off, %out_p, %prev_p, %new_p, %addr;",
            "    .reg .f32 %gamma, %vp0, %vp1, %vn0, %vn1, %d0, %d1, %r0, %r1;",
            "    .reg .b32 %pw<4>, %nw<4>, %ow<4>, %t0, %t1;",
            "    ld.param.u64 %out_p, [p_out];",
            "    ld.param.u64 %prev_p, [p_prev];",
            "    ld.param.u64 %new_p, [p_new];",
            "    ld.param.f32 %gamma, [p_gamma];",
            "    ld.param.u32 %n, [p_n];",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    mov.u32 %r_ntid, %ntid.x;",
            "    mad.lo.u32 %vec_idx, %r_ctaid, %r_ntid, %r_tid;",
            "    shl.b32 %base, %vec_idx, 3;",
            "    setp.ge.u32 %p0, %base, %n;",
            "    @%p0 bra DONE_GR_BF16;",
            "    mul.wide.u32 %off, %base, 2;",
            "    add.u64 %addr, %prev_p, %off;",
            "    ld.global.v4.u32 {%pw0, %pw1, %pw2, %pw3}, [%addr];",
            "    add.u64 %addr, %new_p, %off;",
            "    ld.global.v4.u32 {%nw0, %nw1, %nw2, %nw3}, [%addr];",
        ]
        for i in range(4):
            lines.append(_emit_bf16_unpack_pair(f"%pw{i}", "%vp0", "%vp1", "%t0", "%t1").rstrip())
            lines.append(_emit_bf16_unpack_pair(f"%nw{i}", "%vn0", "%vn1", "%t0", "%t1").rstrip())
            lines.extend([
                "    sub.rn.f32 %d0, %vn0, %vp0;",
                "    fma.rn.f32 %r0, %gamma, %d0, %vp0;",
                "    sub.rn.f32 %d1, %vn1, %vp1;",
                "    fma.rn.f32 %r1, %gamma, %d1, %vp1;",
                f"    cvt.rn.bf16x2.f32 %ow{i}, %r1, %r0;",
            ])
        lines.extend([
            "    add.u64 %addr, %out_p, %off;",
            "    st.global.v4.u32 [%addr], {%ow0, %ow1, %ow2, %ow3};",
            "DONE_GR_BF16:",
            "    ret;",
            "}",
        ])
        return "\n".join(lines) + "\n"

    if "fused_gated_res_f32x4" in body:
        return f"""// Compiled from Rattle `gpu fn {name}` (vec=4xF32 gated residual)
.visible .entry {name}(
    .param .u64 p_out,
    .param .u64 p_prev,
    .param .u64 p_new,
    .param .f32 p_gamma,
    .param .u32 p_n
) {{
    .reg .pred %p0;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %vec_idx, %base, %n;
    .reg .u64 %off, %out_p, %prev_p, %new_p, %addr;
    .reg .f32 %gamma, %vp<4>, %vn<4>, %vd<4>, %vo<4>;
    ld.param.u64 %out_p, [p_out];
    ld.param.u64 %prev_p, [p_prev];
    ld.param.u64 %new_p, [p_new];
    ld.param.f32 %gamma, [p_gamma];
    ld.param.u32 %n, [p_n];
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %vec_idx, %r_ctaid, %r_ntid, %r_tid;
    shl.b32 %base, %vec_idx, 2;
    setp.ge.u32 %p0, %base, %n;
    @%p0 bra DONE_GR_F32;
    mul.wide.u32 %off, %base, 4;
    add.u64 %addr, %prev_p, %off;
    ld.global.v4.f32 {{%vp0, %vp1, %vp2, %vp3}}, [%addr];
    add.u64 %addr, %new_p, %off;
    ld.global.v4.f32 {{%vn0, %vn1, %vn2, %vn3}}, [%addr];
    sub.rn.f32 %vd0, %vn0, %vp0;
    fma.rn.f32 %vo0, %gamma, %vd0, %vp0;
    sub.rn.f32 %vd1, %vn1, %vp1;
    fma.rn.f32 %vo1, %gamma, %vd1, %vp1;
    sub.rn.f32 %vd2, %vn2, %vp2;
    fma.rn.f32 %vo2, %gamma, %vd2, %vp2;
    sub.rn.f32 %vd3, %vn3, %vp3;
    fma.rn.f32 %vo3, %gamma, %vd3, %vp3;
    add.u64 %addr, %out_p, %off;
    st.global.v4.f32 [%addr], {{%vo0, %vo1, %vo2, %vo3}};
DONE_GR_F32:
    ret;
}}
"""

    if "fused_loop_mix_bf16x8" in body:
        lines = [
            f"// Compiled from Rattle `gpu fn {name}` (vec=8xBF16 loop mix)",
            f".visible .entry {name}(",
            "    .param .u64 p_out,",
            "    .param .u64 p_pre,",
            "    .param .u64 p_rec,",
            "    .param .u64 p_cond,",
            "    .param .f32 p_beta,",
            "    .param .f32 p_omb,",
            "    .param .u32 p_d,",
            "    .param .u32 p_n",
            ") {",
            "    .reg .pred %p0;",
            "    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %vec_idx, %base, %n, %d, %col;",
            "    .reg .u64 %off, %coff, %out_p, %pre_p, %rec_p, %cond_p, %addr;",
            "    .reg .f32 %beta, %omb, %fp0, %fp1, %fr0, %fr1, %fc0, %fc1, %a0, %a1;",
            "    .reg .b32 %pw<4>, %rw<4>, %cw<4>, %ow<4>, %t0, %t1;",
            "    ld.param.u64 %out_p, [p_out];",
            "    ld.param.u64 %pre_p, [p_pre];",
            "    ld.param.u64 %rec_p, [p_rec];",
            "    ld.param.u64 %cond_p, [p_cond];",
            "    ld.param.f32 %beta, [p_beta];",
            "    ld.param.f32 %omb, [p_omb];",
            "    ld.param.u32 %d, [p_d];",
            "    ld.param.u32 %n, [p_n];",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ctaid, %ctaid.x;",
            "    mov.u32 %r_ntid, %ntid.x;",
            "    mad.lo.u32 %vec_idx, %r_ctaid, %r_ntid, %r_tid;",
            "    shl.b32 %base, %vec_idx, 3;",
            "    setp.ge.u32 %p0, %base, %n;",
            "    @%p0 bra DONE_LM_BF16;",
            "    rem.u32 %col, %base, %d;",
            "    mul.wide.u32 %off, %base, 2;",
            "    mul.wide.u32 %coff, %col, 2;",
            "    add.u64 %addr, %pre_p, %off;",
            "    ld.global.v4.u32 {%pw0, %pw1, %pw2, %pw3}, [%addr];",
            "    add.u64 %addr, %rec_p, %off;",
            "    ld.global.v4.u32 {%rw0, %rw1, %rw2, %rw3}, [%addr];",
            "    add.u64 %addr, %cond_p, %coff;",
            "    ld.global.v4.u32 {%cw0, %cw1, %cw2, %cw3}, [%addr];",
        ]
        for i in range(4):
            lines.append(_emit_bf16_unpack_pair(f"%pw{i}", "%fp0", "%fp1", "%t0", "%t1").rstrip())
            lines.append(_emit_bf16_unpack_pair(f"%rw{i}", "%fr0", "%fr1", "%t0", "%t1").rstrip())
            lines.append(_emit_bf16_unpack_pair(f"%cw{i}", "%fc0", "%fc1", "%t0", "%t1").rstrip())
            lines.extend([
                "    fma.rn.f32 %a0, %omb, %fp0, %fc0;",
                "    fma.rn.f32 %a0, %beta, %fr0, %a0;",
                "    fma.rn.f32 %a1, %omb, %fp1, %fc1;",
                "    fma.rn.f32 %a1, %beta, %fr1, %a1;",
                f"    cvt.rn.bf16x2.f32 %ow{i}, %a1, %a0;",
            ])
        lines.extend([
            "    add.u64 %addr, %out_p, %off;",
            "    st.global.v4.u32 [%addr], {%ow0, %ow1, %ow2, %ow3};",
            "DONE_LM_BF16:",
            "    ret;",
            "}",
        ])
        return "\n".join(lines) + "\n"

    if "fused_loop_mix_f32x4" in body:
        return f"""// Compiled from Rattle `gpu fn {name}` (vec=4xF32 loop mix)
.visible .entry {name}(
    .param .u64 p_out,
    .param .u64 p_pre,
    .param .u64 p_rec,
    .param .u64 p_cond,
    .param .f32 p_beta,
    .param .f32 p_omb,
    .param .u32 p_d,
    .param .u32 p_n
) {{
    .reg .pred %p0;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %vec_idx, %base, %n, %d, %col;
    .reg .u64 %off, %coff, %out_p, %pre_p, %rec_p, %cond_p, %addr;
    .reg .f32 %beta, %omb, %vp<4>, %vr<4>, %vc<4>, %vo<4>;
    ld.param.u64 %out_p, [p_out];
    ld.param.u64 %pre_p, [p_pre];
    ld.param.u64 %rec_p, [p_rec];
    ld.param.u64 %cond_p, [p_cond];
    ld.param.f32 %beta, [p_beta];
    ld.param.f32 %omb, [p_omb];
    ld.param.u32 %d, [p_d];
    ld.param.u32 %n, [p_n];
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %vec_idx, %r_ctaid, %r_ntid, %r_tid;
    shl.b32 %base, %vec_idx, 2;
    setp.ge.u32 %p0, %base, %n;
    @%p0 bra DONE_LM_F32;
    rem.u32 %col, %base, %d;
    mul.wide.u32 %off, %base, 4;
    mul.wide.u32 %coff, %col, 4;
    add.u64 %addr, %pre_p, %off;
    ld.global.v4.f32 {{%vp0, %vp1, %vp2, %vp3}}, [%addr];
    add.u64 %addr, %rec_p, %off;
    ld.global.v4.f32 {{%vr0, %vr1, %vr2, %vr3}}, [%addr];
    add.u64 %addr, %cond_p, %coff;
    ld.global.v4.f32 {{%vc0, %vc1, %vc2, %vc3}}, [%addr];
    fma.rn.f32 %vo0, %omb, %vp0, %vc0;
    fma.rn.f32 %vo0, %beta, %vr0, %vo0;
    fma.rn.f32 %vo1, %omb, %vp1, %vc1;
    fma.rn.f32 %vo1, %beta, %vr1, %vo1;
    fma.rn.f32 %vo2, %omb, %vp2, %vc2;
    fma.rn.f32 %vo2, %beta, %vr2, %vo2;
    fma.rn.f32 %vo3, %omb, %vp3, %vc3;
    fma.rn.f32 %vo3, %beta, %vr3, %vo3;
    add.u64 %addr, %out_p, %off;
    st.global.v4.f32 [%addr], {{%vo0, %vo1, %vo2, %vo3}};
DONE_LM_F32:
    ret;
}}
"""

    if "fused_euler_lerp_f32x4" in body:
        return f"""// Compiled from Rattle `gpu fn {name}` (vec=4xF32 Euler lerp)
.visible .entry {name}(
    .param .u64 p_out,
    .param .u64 p_a,
    .param .u64 p_b,
    .param .f32 p_r,
    .param .f32 p_omr,
    .param .u32 p_n
) {{
    .reg .pred %p0;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %vec_idx, %base, %n;
    .reg .u64 %off, %out_p, %a_p, %b_p, %addr;
    .reg .f32 %r, %omr, %va<4>, %vb<4>, %vt<4>, %vo<4>;
    ld.param.u64 %out_p, [p_out];
    ld.param.u64 %a_p, [p_a];
    ld.param.u64 %b_p, [p_b];
    ld.param.f32 %r, [p_r];
    ld.param.f32 %omr, [p_omr];
    ld.param.u32 %n, [p_n];
    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %vec_idx, %r_ctaid, %r_ntid, %r_tid;
    shl.b32 %base, %vec_idx, 2;
    setp.ge.u32 %p0, %base, %n;
    @%p0 bra DONE_EL_F32;
    mul.wide.u32 %off, %base, 4;
    add.u64 %addr, %a_p, %off;
    ld.global.v4.f32 {{%va0, %va1, %va2, %va3}}, [%addr];
    add.u64 %addr, %b_p, %off;
    ld.global.v4.f32 {{%vb0, %vb1, %vb2, %vb3}}, [%addr];
    mul.rn.f32 %vt0, %omr, %vb0;
    fma.rn.f32 %vo0, %r, %va0, %vt0;
    mul.rn.f32 %vt1, %omr, %vb1;
    fma.rn.f32 %vo1, %r, %va1, %vt1;
    mul.rn.f32 %vt2, %omr, %vb2;
    fma.rn.f32 %vo2, %r, %va2, %vt2;
    mul.rn.f32 %vt3, %omr, %vb3;
    fma.rn.f32 %vo3, %r, %va3, %vt3;
    add.u64 %addr, %out_p, %off;
    st.global.v4.f32 [%addr], {{%vo0, %vo1, %vo2, %vo3}};
DONE_EL_F32:
    ret;
}}
"""
    raise ValueError(f"Unsupported Rattle GPU body in {name}")


def compile_rt_to_sm87(rt_path: Path, ptx_out: Path, cubin_out: Path, ptxas: str = "/usr/local/cuda/bin/ptxas"):
    src = rt_path.read_text()
    kernels = parse_rt_gpu_module(src)
    header = (
        "// SPDX-License-Identifier: Apache-2.0\n"
        f"// Generated by rattle-ptx from {rt_path.name}\n"
        ".version 8.5\n"
        ".target sm_87\n"
        ".address_size 64\n\n"
    )
    ptx = header + "\n".join(emit_ptx_for_kernel(k) for k in kernels)
    ptx_out.write_text(ptx)
    subprocess.run([ptxas, "-arch=sm_87", "-O3", str(ptx_out), "-o", str(cubin_out)], check=True)
    return {
        "source_rt": str(rt_path),
        "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "kernels_compiled": [
            {"name": k["name"], "vec": k["vec"], "dtype": k["dtype"], "requires": k["requires"], "ensures": k["ensures"]}
            for k in kernels
        ],
        "ptx_path": str(ptx_out),
        "ptx_sha256": hashlib.sha256(ptx.encode()).hexdigest(),
        "cubin_path": str(cubin_out),
        "cubin_bytes": cubin_out.stat().st_size,
        "cubin_sha256": hashlib.file_digest(cubin_out.open("rb"), "sha256").hexdigest(),
    }


def main():
    ap = argparse.ArgumentParser(description="Rattle GPU Compiler (rattle-ptx) for SM87")
    ap.add_argument("source", type=Path)
    ap.add_argument("--emit-ptx", type=Path, required=True)
    ap.add_argument("--emit-cubin", type=Path, required=True)
    ap.add_argument("--ptxas", default="/usr/local/cuda/bin/ptxas")
    args = ap.parse_args()
    info = compile_rt_to_sm87(args.source, args.emit_ptx, args.emit_cubin, args.ptxas)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
