#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build, zero-spill verify (ptxas -arch=sm_75 -O3 --verbose), and 3-seed silicon verify
`rattle_vast_sm75_train.sm75.cubin` on NVIDIA GeForce GTX 1660 SUPER (Turing SM 7.5)."""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

OUT_DIR = Path("/tmp/rattle_sm75_train_build")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RT_CONTRACTS = r"""// SPDX-License-Identifier: Apache-2.0
//! Rattle SM 7.5 (Turing TU116 GTX 1660 SUPER) Training Kernels — Contracts & Invariants.
//! Zero-spill PTX verified by `ptxas -arch=sm_75 -O3 --verbose` (0 stack frame, 0 spill loads/stores).

#[target(sm_75)]
gpu fn rattle_vg_fp16_to_fp32_transpose_sm75(out_kn: *mut f32, in_nk: *const u16, N: u32, K: u32)
requires { N > 0 && K > 0 && (N % 32) == 0 && (K % 32) == 0 }
ensures { forall n < N, k < K: out_kn[k * N + n] == f32_from_f16(in_nk[n * K + k]) }
{ tile32x32_pad33_f16_to_f32_transpose(out_kn, in_nk, N, K); }

#[target(sm_75)]
gpu fn rattle_vg_fp16_to_fp32_qkv_transpose_sm75(out_k3n: *mut f32, wq: *const u16, wk: *const u16, wv: *const u16, N: u32, K: u32)
requires { N > 0 && K > 0 && (N % 32) == 0 && (K % 32) == 0 }
ensures { forall p < 3, n < N, k < K: out_k3n[k * (3 * N) + p * N + n] == f32_from_f16(w_p[n * K + k]) }
{ tile32x32_pad33_qkv_f16_to_f32_transpose(out_k3n, wq, wk, wv, N, K); }

#[target(sm_75)]
gpu fn rattle_vg_fp16_to_fp32_vec4_sm75(out_f32: *mut f32, in_f16: *const u16, n: u32)
requires { (n % 4) == 0 }
ensures { forall i < n: out_f32[i] == f32_from_f16(in_f16[i]) }
{ vec4_f16_to_f32(out_f32, in_f16, n); }

#[target(sm_75)]
gpu fn rattle_vg_bias_relu_f32_sm75(out_f32: *mut f32, in_f32: *const f32, bias_f32: *const f32, rows: u32, cols: u32)
requires { (cols % 4) == 0 && rows > 0 && cols > 0 }
ensures { forall r < rows, c < cols: out_f32[r * cols + c] == max(0.0, in_f32[r * cols + c] + bias_f32[c]) }
{ vec4_bias_relu_f32(out_f32, in_f32, bias_f32, rows, cols); }

#[target(sm_75)]
gpu fn rattle_vg_bias_relu_bwd_f32_sm75(grad_in: *mut f32, grad_out: *const f32, out_relu: *const f32, n: u32)
requires { (n % 4) == 0 }
ensures { forall i < n: grad_in[i] == (if out_relu[i] > 0.0 { grad_out[i] } else { 0.0 }) }
{ vec4_relu_bwd_f32(grad_in, grad_out, out_relu, n); }

#[target(sm_75)]
gpu fn rattle_vg_ln_adaln_f32_sm75(out_f32: *mut f32, xnorm_f32: *mut f32, rstd_f32: *mut f32, x: *const f32, ln_w: *const f32, ln_b: *const f32, s: *const f32, b: *const f32, rows: u32, tps: u32, per_sample: u32)
requires { rows > 0 && tps > 0 && d == 1024 }
ensures { forall r < rows, c < 1024: out_f32[r*1024+c] == (xnorm[r,c]*ln_w[c] + ln_b[c])*s[sid,c] + b[sid,c] }
{ warp_shuffle_ln1024_adaln_f32(out_f32, xnorm_f32, rstd_f32, x, ln_w, ln_b, s, b, rows, tps, per_sample); }

#[target(sm_75)]
gpu fn rattle_vg_resgate_f32_sm75(out_f32: *mut f32, x: *const f32, sub: *const f32, rg: *const f32, rows: u32, d: u32, tps: u32, per_sample: u32)
requires { (d % 4) == 0 && rows > 0 && tps > 0 }
ensures { forall r < rows, c < d: out_f32[r*d+c] == fma(rg[sid,c], sub[r*d+c], x[r*d+c]) }
{ vec4_resgate_f32(out_f32, x, sub, rg, rows, d, tps, per_sample); }

#[target(sm_75)]
gpu fn rattle_vg_elr_adaptive_delta_f32_sm75(out_f32: *mut f32, state: *const f32, cur: *const f32, gl: *const f32, alpha_sp: *const f32, eg: *const f32, rows: u32, d: u32, tps: u32, per_sample: u32, is_first: u32)
requires { (d % 4) == 0 && rows > 0 && tps > 0 }
ensures { forall r < rows, c < d: out_f32[r*d+c] == adaptive_delta(state, cur, gl, alpha_sp, eg, is_first) }
{ vec4_elr_adaptive_delta_f32(out_f32, state, cur, gl, alpha_sp, eg, rows, d, tps, per_sample, is_first); }

#[target(sm_75)]
gpu fn rattle_vg_grad_sqnorm_f16_sm75(out_sq: *mut f32, out_nonfin: *mut u32, g_f16: *const u16, n: u32)
requires { (n % 4) == 0 }
ensures { out_nonfin == 0 ==> *out_sq += sum_i f32_from_f16(g_f16[i])^2 }
{ warp_reduce_grad_sqnorm_f16(out_sq, out_nonfin, g_f16, n); }

#[target(sm_75)]
gpu fn rattle_clb_pack_int4_sm75(out_q: *mut u32, w: *const f32, anchor: *const f32, inv_scale: f32, n: u32)
requires { (n % 8) == 0 && n <= 268435456 }
ensures { forall i < n: nibble(out_q, i) == clamp(round_to_even((w[i]-anchor[i])*inv_scale), -8, 7) + 8 }
{ int4_pack8_sm75(out_q, w, anchor, inv_scale, n); }

#[target(sm_75)]
gpu fn rattle_clb_inv_edm_weight_sm75(out_w: *mut f32, t_in: *const f32, c_sq: f32, n: u32)
requires { c_sq > 0.0 }
ensures { forall i < n: 0.0 < out_w[i] && out_w[i] <= 1.0 }
{ inv_edm_snr_sm75(out_w, t_in, c_sq, n); }
"""


def emit_fp16_to_fp32_transpose() -> str:
    return """
.visible .entry rattle_vg_fp16_to_fp32_transpose_sm75(
    .param .u64 p_out, .param .u64 p_in, .param .u32 p_N, .param .u32 p_K
) {
    .shared .align 4 .b8 sh_raw[4224];
    .reg .pred %p0;
    .reg .b16 %h0;
    .reg .u32 %tx, %ty, %bx, %by, %N, %K, %n_base, %k_base, %r, %n_idx, %k_idx, %sh_off, %sh_base;
    .reg .u64 %po, %pi, %off, %col64, %addr;
    .reg .f32 %f0;

    ld.param.u64 %po, [p_out];
    ld.param.u64 %pi, [p_in];
    ld.param.u32 %N, [p_N];
    ld.param.u32 %K, [p_K];

    mov.u32 %tx, %tid.x;
    mov.u32 %ty, %tid.y;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %by, %ctaid.y;

    shl.b32 %k_base, %bx, 5;
    shl.b32 %n_base, %by, 5;
    mov.u32 %sh_base, sh_raw;

    add.u32 %k_idx, %k_base, %tx;
    cvt.u64.u32 %col64, %k_idx;
    mov.u32 %r, %ty;
L_TR_LD:
    add.u32 %n_idx, %n_base, %r;
    setp.lt.u32 %p0, %n_idx, %N;
    @!%p0 bra L_TR_LD_NEXT;
    setp.lt.u32 %p0, %k_idx, %K;
    @!%p0 bra L_TR_LD_NEXT;
    mad.wide.u32 %off, %n_idx, %K, %col64;
    shl.b64 %off, %off, 1;
    add.u64 %addr, %pi, %off;
    ld.global.b16 %h0, [%addr];
    cvt.f32.f16 %f0, %h0;
    mad.lo.u32 %sh_off, %r, 33, %tx;
    shl.b32 %sh_off, %sh_off, 2;
    add.u32 %sh_off, %sh_base, %sh_off;
    st.shared.f32 [%sh_off], %f0;
L_TR_LD_NEXT:
    add.u32 %r, %r, 8;
    setp.lt.u32 %p0, %r, 32;
    @%p0 bra L_TR_LD;

    bar.sync 0;

    add.u32 %n_idx, %n_base, %tx;
    cvt.u64.u32 %col64, %n_idx;
    mov.u32 %r, %ty;
L_TR_ST:
    add.u32 %k_idx, %k_base, %r;
    setp.lt.u32 %p0, %k_idx, %K;
    @!%p0 bra L_TR_ST_NEXT;
    setp.lt.u32 %p0, %n_idx, %N;
    @!%p0 bra L_TR_ST_NEXT;
    mad.lo.u32 %sh_off, %tx, 33, %r;
    shl.b32 %sh_off, %sh_off, 2;
    add.u32 %sh_off, %sh_base, %sh_off;
    ld.shared.f32 %f0, [%sh_off];
    mad.wide.u32 %off, %k_idx, %N, %col64;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %po, %off;
    st.global.f32 [%addr], %f0;
L_TR_ST_NEXT:
    add.u32 %r, %r, 8;
    setp.lt.u32 %p0, %r, 32;
    @%p0 bra L_TR_ST;
    ret;
}"""


def emit_fp16_to_fp32_qkv_transpose() -> str:
    return """
.visible .entry rattle_vg_fp16_to_fp32_qkv_transpose_sm75(
    .param .u64 p_out, .param .u64 p_wq, .param .u64 p_wk, .param .u64 p_wv,
    .param .u32 p_N, .param .u32 p_K
) {
    .shared .align 4 .b8 sh_raw[4224];
    .reg .pred %p0, %p1;
    .reg .b16 %h0;
    .reg .u32 %tx, %ty, %bx, %by, %bz, %N, %K, %N3, %n_base, %k_base, %r, %n_idx, %k_idx, %col_out, %sh_off, %sh_base;
    .reg .u64 %po, %pi, %pwq, %pwk, %pwv, %off, %col64, %addr;
    .reg .f32 %f0;

    ld.param.u64 %po, [p_out];
    ld.param.u64 %pwq, [p_wq];
    ld.param.u64 %pwk, [p_wk];
    ld.param.u64 %pwv, [p_wv];
    ld.param.u32 %N, [p_N];
    ld.param.u32 %K, [p_K];

    mov.u32 %tx, %tid.x;
    mov.u32 %ty, %tid.y;
    mov.u32 %bx, %ctaid.x;
    mov.u32 %by, %ctaid.y;
    mov.u32 %bz, %ctaid.z;

    setp.eq.u32 %p0, %bz, 0;
    setp.eq.u32 %p1, %bz, 1;
    selp.u64 %pi, %pwk, %pwv, %p1;
    selp.u64 %pi, %pwq, %pi, %p0;

    mul.lo.u32 %N3, %N, 3;
    shl.b32 %k_base, %bx, 5;
    shl.b32 %n_base, %by, 5;
    mov.u32 %sh_base, sh_raw;

    add.u32 %k_idx, %k_base, %tx;
    cvt.u64.u32 %col64, %k_idx;
    mov.u32 %r, %ty;
L_QKV_LD:
    add.u32 %n_idx, %n_base, %r;
    setp.lt.u32 %p0, %n_idx, %N;
    @!%p0 bra L_QKV_LD_NEXT;
    setp.lt.u32 %p0, %k_idx, %K;
    @!%p0 bra L_QKV_LD_NEXT;
    mad.wide.u32 %off, %n_idx, %K, %col64;
    shl.b64 %off, %off, 1;
    add.u64 %addr, %pi, %off;
    ld.global.b16 %h0, [%addr];
    cvt.f32.f16 %f0, %h0;
    mad.lo.u32 %sh_off, %r, 33, %tx;
    shl.b32 %sh_off, %sh_off, 2;
    add.u32 %sh_off, %sh_base, %sh_off;
    st.shared.f32 [%sh_off], %f0;
L_QKV_LD_NEXT:
    add.u32 %r, %r, 8;
    setp.lt.u32 %p0, %r, 32;
    @%p0 bra L_QKV_LD;

    bar.sync 0;

    add.u32 %n_idx, %n_base, %tx;
    mad.lo.u32 %col_out, %bz, %N, %n_idx;
    cvt.u64.u32 %col64, %col_out;
    mov.u32 %r, %ty;
L_QKV_ST:
    add.u32 %k_idx, %k_base, %r;
    setp.lt.u32 %p0, %k_idx, %K;
    @!%p0 bra L_QKV_ST_NEXT;
    setp.lt.u32 %p0, %n_idx, %N;
    @!%p0 bra L_QKV_ST_NEXT;
    mad.lo.u32 %sh_off, %tx, 33, %r;
    shl.b32 %sh_off, %sh_off, 2;
    add.u32 %sh_off, %sh_base, %sh_off;
    ld.shared.f32 %f0, [%sh_off];
    mad.wide.u32 %off, %k_idx, %N3, %col64;
    shl.b64 %off, %off, 2;
    add.u64 %addr, %po, %off;
    st.global.f32 [%addr], %f0;
L_QKV_ST_NEXT:
    add.u32 %r, %r, 8;
    setp.lt.u32 %p0, %r, 32;
    @%p0 bra L_QKV_ST;
    ret;
}"""


def emit_fp16_to_fp32_vec4() -> str:
    return """
.visible .entry rattle_vg_fp16_to_fp32_vec4_sm75(
    .param .u64 p_out, .param .u64 p_in, .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .u32 %rtid, %cta, %nt, %gid, %idx, %n, %u0, %u1;
    .reg .u64 %po, %pi, %off2, %off4, %addr;
    .reg .f32 %f0, %f1, %f2, %f3;

    ld.param.u64 %po, [p_out];
    ld.param.u64 %pi, [p_in];
    ld.param.u32 %n, [p_n];
    mov.u32 %rtid, %tid.x;
    mov.u32 %cta, %ctaid.x;
    mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid;
    shl.b32 %idx, %gid, 2;
    setp.ge.u32 %p0, %idx, %n;
    @%p0 ret;

    mul.wide.u32 %off2, %idx, 2;
    add.u64 %addr, %pi, %off2;
    ld.global.v2.u32 {%u0, %u1}, [%addr];
    mov.b32 {%h0, %h1}, %u0;
    mov.b32 {%h2, %h3}, %u1;
    cvt.f32.f16 %f0, %h0;
    cvt.f32.f16 %f1, %h1;
    cvt.f32.f16 %f2, %h2;
    cvt.f32.f16 %f3, %h3;

    mul.wide.u32 %off4, %idx, 4;
    add.u64 %addr, %po, %off4;
    st.global.v4.f32 [%addr], {%f0, %f1, %f2, %f3};
    ret;
}"""


def emit_bias_relu_f32() -> str:
    return """
.visible .entry rattle_vg_bias_relu_f32_sm75(
    .param .u64 p_out, .param .u64 p_in, .param .u64 p_bias,
    .param .u32 p_rows, .param .u32 p_cols
) {
    .reg .pred %p0;
    .reg .u32 %rtid, %cta, %nt, %gid, %idx, %tot, %cols, %rows, %col;
    .reg .u64 %po, %pi, %pb, %off, %addr;
    .reg .f32 %x0, %x1, %x2, %x3, %b0, %b1, %b2, %b3;

    ld.param.u64 %po, [p_out];
    ld.param.u64 %pi, [p_in];
    ld.param.u64 %pb, [p_bias];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %cols, [p_cols];

    mul.lo.u32 %tot, %rows, %cols;
    mov.u32 %rtid, %tid.x;
    mov.u32 %cta, %ctaid.x;
    mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid;
    shl.b32 %idx, %gid, 2;
    setp.ge.u32 %p0, %idx, %tot;
    @%p0 ret;

    rem.u32 %col, %idx, %cols;
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %pi, %off;
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%addr];

    mul.wide.u32 %off, %col, 4;
    add.u64 %addr, %pb, %off;
    ld.global.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];

    add.rn.f32 %x0, %x0, %b0; max.f32 %x0, %x0, 0f00000000;
    add.rn.f32 %x1, %x1, %b1; max.f32 %x1, %x1, 0f00000000;
    add.rn.f32 %x2, %x2, %b2; max.f32 %x2, %x2, 0f00000000;
    add.rn.f32 %x3, %x3, %b3; max.f32 %x3, %x3, 0f00000000;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %po, %off;
    st.global.v4.f32 [%addr], {%x0, %x1, %x2, %x3};
    ret;
}"""


def emit_bias_relu_bwd_f32() -> str:
    return """
.visible .entry rattle_vg_bias_relu_bwd_f32_sm75(
    .param .u64 p_gin, .param .u64 p_gout, .param .u64 p_out, .param .u32 p_n
) {
    .reg .pred %p0, %m0, %m1, %m2, %m3;
    .reg .u32 %rtid, %cta, %nt, %gid, %idx, %n;
    .reg .u64 %pgi, %pgo, %po, %off, %addr;
    .reg .f32 %g0, %g1, %g2, %g3, %y0, %y1, %y2, %y3;

    ld.param.u64 %pgi, [p_gin];
    ld.param.u64 %pgo, [p_gout];
    ld.param.u64 %po, [p_out];
    ld.param.u32 %n, [p_n];

    mov.u32 %rtid, %tid.x;
    mov.u32 %cta, %ctaid.x;
    mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid;
    shl.b32 %idx, %gid, 2;
    setp.ge.u32 %p0, %idx, %n;
    @%p0 ret;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %pgo, %off;
    ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%addr];
    add.u64 %addr, %po, %off;
    ld.global.v4.f32 {%y0, %y1, %y2, %y3}, [%addr];

    setp.gt.f32 %m0, %y0, 0f00000000; selp.f32 %g0, %g0, 0f00000000, %m0;
    setp.gt.f32 %m1, %y1, 0f00000000; selp.f32 %g1, %g1, 0f00000000, %m1;
    setp.gt.f32 %m2, %y2, 0f00000000; selp.f32 %g2, %g2, 0f00000000, %m2;
    setp.gt.f32 %m3, %y3, 0f00000000; selp.f32 %g3, %g3, 0f00000000, %m3;

    add.u64 %addr, %pgi, %off;
    st.global.v4.f32 [%addr], {%g0, %g1, %g2, %g3};
    ret;
}"""


def emit_ln_adaln_f32() -> str:
    return """
.visible .entry rattle_vg_ln_adaln_f32_sm75(
    .param .u64 p_out, .param .u64 p_xnorm, .param .u64 p_rstd,
    .param .u64 p_x, .param .u64 p_lnw, .param .u64 p_lnb,
    .param .u64 p_s, .param .u64 p_b,
    .param .u32 p_rows, .param .u32 p_tps, .param .u32 p_per_sample
) {
    .shared .align 4 .b8 sh_mem[64];
    .reg .pred %p0, %p1, %p2;
    .reg .u32 %rtid, %row, %rows, %tps, %ps, %col, %lane, %warp, %sid, %s_off, %sh_base, %sh_a;
    .reg .u64 %po, %pxn, %prs, %px, %plw, %plb, %ps_ptr, %pb_ptr, %off, %row_off, %addr;
    .reg .f32 %x0, %x1, %x2, %x3, %w0, %w1, %w2, %w3, %b0, %b1, %b2, %b3;
    .reg .f32 %s0, %s1, %s2, %s3, %ab0, %ab1, %ab2, %ab3;
    .reg .f32 %lsum, %lsq, %tmp, %mean, %var, %rstd;

    ld.param.u64 %po, [p_out];
    ld.param.u64 %pxn, [p_xnorm];
    ld.param.u64 %prs, [p_rstd];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %plw, [p_lnw];
    ld.param.u64 %plb, [p_lnb];
    ld.param.u64 %ps_ptr, [p_s];
    ld.param.u64 %pb_ptr, [p_b];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %tps, [p_tps];
    ld.param.u32 %ps, [p_per_sample];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %rows;
    @%p0 ret;

    mov.u32 %rtid, %tid.x;
    shl.b32 %col, %rtid, 2;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mov.u32 %sh_base, sh_mem;

    mul.wide.u32 %row_off, %row, 4096;
    mul.wide.u32 %off, %col, 4;
    add.u64 %addr, %px, %row_off;
    add.u64 %addr, %addr, %off;
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%addr];

    add.rn.f32 %lsum, %x0, %x1;
    add.rn.f32 %tmp, %x2, %x3;
    add.rn.f32 %lsum, %lsum, %tmp;

    shfl.sync.bfly.b32 %tmp, %lsum, 16, 31, 0xffffffff; add.rn.f32 %lsum, %lsum, %tmp;
    shfl.sync.bfly.b32 %tmp, %lsum, 8, 31, 0xffffffff;  add.rn.f32 %lsum, %lsum, %tmp;
    shfl.sync.bfly.b32 %tmp, %lsum, 4, 31, 0xffffffff;  add.rn.f32 %lsum, %lsum, %tmp;
    shfl.sync.bfly.b32 %tmp, %lsum, 2, 31, 0xffffffff;  add.rn.f32 %lsum, %lsum, %tmp;
    shfl.sync.bfly.b32 %tmp, %lsum, 1, 31, 0xffffffff;  add.rn.f32 %lsum, %lsum, %tmp;

    setp.eq.u32 %p0, %lane, 0;
    @%p0 shl.b32 %sh_a, %warp, 2;
    @%p0 add.u32 %sh_a, %sh_base, %sh_a;
    @%p0 st.shared.f32 [%sh_a], %lsum;
    bar.sync 0;

    ld.shared.f32 %mean, [%sh_base];
    ld.shared.f32 %tmp, [%sh_base + 4];  add.rn.f32 %mean, %mean, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 8];  add.rn.f32 %mean, %mean, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 12]; add.rn.f32 %mean, %mean, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 16]; add.rn.f32 %mean, %mean, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 20]; add.rn.f32 %mean, %mean, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 24]; add.rn.f32 %mean, %mean, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 28]; add.rn.f32 %mean, %mean, %tmp;
    mul.rn.f32 %mean, %mean, 0f3a800000;

    sub.rn.f32 %x0, %x0, %mean;
    sub.rn.f32 %x1, %x1, %mean;
    sub.rn.f32 %x2, %x2, %mean;
    sub.rn.f32 %x3, %x3, %mean;

    mul.rn.f32 %lsq, %x0, %x0;
    fma.rn.f32 %lsq, %x1, %x1, %lsq;
    fma.rn.f32 %lsq, %x2, %x2, %lsq;
    fma.rn.f32 %lsq, %x3, %x3, %lsq;

    shfl.sync.bfly.b32 %tmp, %lsq, 16, 31, 0xffffffff; add.rn.f32 %lsq, %lsq, %tmp;
    shfl.sync.bfly.b32 %tmp, %lsq, 8, 31, 0xffffffff;  add.rn.f32 %lsq, %lsq, %tmp;
    shfl.sync.bfly.b32 %tmp, %lsq, 4, 31, 0xffffffff;  add.rn.f32 %lsq, %lsq, %tmp;
    shfl.sync.bfly.b32 %tmp, %lsq, 2, 31, 0xffffffff;  add.rn.f32 %lsq, %lsq, %tmp;
    shfl.sync.bfly.b32 %tmp, %lsq, 1, 31, 0xffffffff;  add.rn.f32 %lsq, %lsq, %tmp;

    @%p0 shl.b32 %sh_a, %warp, 2;
    @%p0 add.u32 %sh_a, %sh_a, 32;
    @%p0 add.u32 %sh_a, %sh_base, %sh_a;
    @%p0 st.shared.f32 [%sh_a], %lsq;
    bar.sync 0;

    ld.shared.f32 %var, [%sh_base + 32];
    ld.shared.f32 %tmp, [%sh_base + 36]; add.rn.f32 %var, %var, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 40]; add.rn.f32 %var, %var, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 44]; add.rn.f32 %var, %var, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 48]; add.rn.f32 %var, %var, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 52]; add.rn.f32 %var, %var, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 56]; add.rn.f32 %var, %var, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 60]; add.rn.f32 %var, %var, %tmp;
    fma.rn.f32 %var, %var, 0f3a800000, 0f3727c5ac;
    sqrt.rn.f32 %tmp, %var;
    div.rn.f32 %rstd, 0f3f800000, %tmp;

    setp.eq.u32 %p1, %rtid, 0;
    setp.ne.u64 %p2, %prs, 0;
    and.pred %p1, %p1, %p2;
    @%p1 mul.wide.u32 %addr, %row, 4;
    @%p1 add.u64 %addr, %prs, %addr;
    @%p1 st.global.f32 [%addr], %rstd;

    mul.rn.f32 %x0, %x0, %rstd;
    mul.rn.f32 %x1, %x1, %rstd;
    mul.rn.f32 %x2, %x2, %rstd;
    mul.rn.f32 %x3, %x3, %rstd;

    setp.ne.u64 %p2, %pxn, 0;
    @%p2 add.u64 %addr, %pxn, %row_off;
    @%p2 add.u64 %addr, %addr, %off;
    @%p2 st.global.v4.f32 [%addr], {%x0, %x1, %x2, %x3};

    add.u64 %addr, %plw, %off; ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    add.u64 %addr, %plb, %off; ld.global.v4.f32 {%b0, %b1, %b2, %b3}, [%addr];

    fma.rn.f32 %x0, %x0, %w0, %b0;
    fma.rn.f32 %x1, %x1, %w1, %b1;
    fma.rn.f32 %x2, %x2, %w2, %b2;
    fma.rn.f32 %x3, %x3, %w3, %b3;

    setp.ne.u64 %p2, %ps_ptr, 0;
    @!%p2 bra L_LN_STORE;
    setp.ne.u32 %p1, %ps, 0;
    div.u32 %sid, %row, %tps;
    selp.u32 %sid, %sid, 0, %p1;
    shl.b32 %s_off, %sid, 12;
    cvt.u64.u32 %addr, %s_off;
    add.u64 %addr, %addr, %off;
    add.u64 %addr, %ps_ptr, %addr; ld.global.v4.f32 {%s0, %s1, %s2, %s3}, [%addr];
    cvt.u64.u32 %addr, %s_off;
    add.u64 %addr, %addr, %off;
    add.u64 %addr, %pb_ptr, %addr; ld.global.v4.f32 {%ab0, %ab1, %ab2, %ab3}, [%addr];
    fma.rn.f32 %x0, %x0, %s0, %ab0;
    fma.rn.f32 %x1, %x1, %s1, %ab1;
    fma.rn.f32 %x2, %x2, %s2, %ab2;
    fma.rn.f32 %x3, %x3, %s3, %ab3;

L_LN_STORE:
    add.u64 %addr, %po, %row_off;
    add.u64 %addr, %addr, %off;
    st.global.v4.f32 [%addr], {%x0, %x1, %x2, %x3};
    ret;
}"""


def emit_resgate_f32() -> str:
    return """
.visible .entry rattle_vg_resgate_f32_sm75(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_sub, .param .u64 p_rg,
    .param .u32 p_rows, .param .u32 p_d, .param .u32 p_tps, .param .u32 p_per_sample
) {
    .reg .pred %p0, %p1;
    .reg .u32 %rtid, %cta, %nt, %gid, %idx, %tot, %rows, %d, %tps, %ps, %row, %col, %sid, %rg_idx;
    .reg .u64 %po, %px, %psub, %prg, %off, %addr;
    .reg .f32 %x0, %x1, %x2, %x3, %s0, %s1, %s2, %s3, %g0, %g1, %g2, %g3;

    ld.param.u64 %po, [p_out];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %psub, [p_sub];
    ld.param.u64 %prg, [p_rg];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %d, [p_d];
    ld.param.u32 %tps, [p_tps];
    ld.param.u32 %ps, [p_per_sample];

    mul.lo.u32 %tot, %rows, %d;
    mov.u32 %rtid, %tid.x;
    mov.u32 %cta, %ctaid.x;
    mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid;
    shl.b32 %idx, %gid, 2;
    setp.ge.u32 %p0, %idx, %tot;
    @%p0 ret;

    div.u32 %row, %idx, %d;
    rem.u32 %col, %idx, %d;
    setp.ne.u32 %p1, %ps, 0;
    div.u32 %sid, %row, %tps;
    selp.u32 %sid, %sid, 0, %p1;
    mad.lo.u32 %rg_idx, %sid, %d, %col;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %px, %off; ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%addr];
    add.u64 %addr, %psub, %off; ld.global.v4.f32 {%s0, %s1, %s2, %s3}, [%addr];
    mul.wide.u32 %off, %rg_idx, 4;
    add.u64 %addr, %prg, %off; ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%addr];

    fma.rn.f32 %x0, %g0, %s0, %x0;
    fma.rn.f32 %x1, %g1, %s1, %x1;
    fma.rn.f32 %x2, %g2, %s2, %x2;
    fma.rn.f32 %x3, %g3, %s3, %x3;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %po, %off;
    st.global.v4.f32 [%addr], {%x0, %x1, %x2, %x3};
    ret;
}"""


def emit_elr_adaptive_delta_f32() -> str:
    lines = ["""
.visible .entry rattle_vg_elr_adaptive_delta_f32_sm75(
    .param .u64 p_out, .param .u64 p_st, .param .u64 p_cu,
    .param .u64 p_gl, .param .u64 p_alpha, .param .u64 p_eg,
    .param .u32 p_rows, .param .u32 p_d, .param .u32 p_tps,
    .param .u32 p_per_sample, .param .u32 p_is_first
) {
    .reg .pred %p0, %p1, %pfirst;
    .reg .u32 %rtid, %cta, %nt, %gid, %idx, %tot, %rows, %d, %tps, %ps, %isf, %row, %col, %sid, %eg_idx;
    .reg .u64 %po, %pst, %pcu, %pgl, %pal, %peg, %off, %addr;
    .reg .f32 %st0, %st1, %st2, %st3, %cu0, %cu1, %cu2, %cu3;
    .reg .f32 %gl0, %gl1, %gl2, %gl3, %al0, %al1, %al2, %al3, %eg0, %eg1, %eg2, %eg3;
    .reg .f32 %t, %beta, %delta, %base, %coef, %res0, %res1, %res2, %res3;

    ld.param.u64 %po, [p_out];
    ld.param.u64 %pst, [p_st];
    ld.param.u64 %pcu, [p_cu];
    ld.param.u64 %pgl, [p_gl];
    ld.param.u64 %pal, [p_alpha];
    ld.param.u64 %peg, [p_eg];
    ld.param.u32 %rows, [p_rows];
    ld.param.u32 %d, [p_d];
    ld.param.u32 %tps, [p_tps];
    ld.param.u32 %ps, [p_per_sample];
    ld.param.u32 %isf, [p_is_first];

    mul.lo.u32 %tot, %rows, %d;
    mov.u32 %rtid, %tid.x;
    mov.u32 %cta, %ctaid.x;
    mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid;
    shl.b32 %idx, %gid, 2;
    setp.ge.u32 %p0, %idx, %tot;
    @%p0 ret;

    div.u32 %row, %idx, %d;
    rem.u32 %col, %idx, %d;
    setp.ne.u32 %p1, %ps, 0;
    div.u32 %sid, %row, %tps;
    selp.u32 %sid, %sid, 0, %p1;
    mad.lo.u32 %eg_idx, %sid, %d, %col;
    setp.ne.u32 %pfirst, %isf, 0;

    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %pst, %off; ld.global.v4.f32 {%st0, %st1, %st2, %st3}, [%addr];
    add.u64 %addr, %pcu, %off; ld.global.v4.f32 {%cu0, %cu1, %cu2, %cu3}, [%addr];
    add.u64 %addr, %pgl, %off; ld.global.v4.f32 {%gl0, %gl1, %gl2, %gl3}, [%addr];
    mul.wide.u32 %off, %col, 4;
    add.u64 %addr, %pal, %off; ld.global.v4.f32 {%al0, %al1, %al2, %al3}, [%addr];
    mul.wide.u32 %off, %eg_idx, 4;
    add.u64 %addr, %peg, %off; ld.global.v4.f32 {%eg0, %eg1, %eg2, %eg3}, [%addr];"""]
    for i in range(4):
        lines.append(f"""
    neg.f32 %t, %gl{i};
    mul.rn.f32 %t, %t, 0f3fb8aa3b;
    ex2.approx.f32 %t, %t;
    add.rn.f32 %t, %t, 0f3f800000;
    div.rn.f32 %beta, %al{i}, %t;
    sub.rn.f32 %delta, %cu{i}, %st{i};
    sub.rn.f32 %t, %beta, 0f3f800000;
    selp.f32 %coef, %t, %beta, %pfirst;
    selp.f32 %base, %cu{i}, %st{i}, %pfirst;
    mul.rn.f32 %coef, %eg{i}, %coef;
    fma.rn.f32 %res{i}, %coef, %delta, %base;""")
    lines.append("""
    mul.wide.u32 %off, %idx, 4;
    add.u64 %addr, %po, %off;
    st.global.v4.f32 [%addr], {%res0, %res1, %res2, %res3};
    ret;
}""")
    return "\n".join(lines)


def emit_grad_sqnorm_f16() -> str:
    return """
.visible .entry rattle_vg_grad_sqnorm_f16_sm75(
    .param .u64 p_sq, .param .u64 p_nf, .param .u64 p_g, .param .u32 p_n
) {
    .shared .align 4 .b8 sh_sq[32];
    .reg .pred %p0, %p1;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .u32 %rtid, %cta, %nt, %ncta, %lane, %warp, %gid, %stride, %idx, %n, %u0, %u1, %nf, %sh_base, %sh_a, %old_u;
    .reg .u64 %psq, %pnf, %pg, %off, %addr;
    .reg .f32 %f0, %f1, %f2, %f3, %acc, %tmp, %old_f;

    ld.param.u64 %psq, [p_sq];
    ld.param.u64 %pnf, [p_nf];
    ld.param.u64 %pg, [p_g];
    ld.param.u32 %n, [p_n];

    mov.u32 %rtid, %tid.x;
    mov.u32 %cta, %ctaid.x;
    mov.u32 %nt, %ntid.x;
    mov.u32 %ncta, %nctaid.x;
    and.b32 %lane, %rtid, 31;
    shr.u32 %warp, %rtid, 5;
    mad.lo.u32 %gid, %cta, %nt, %rtid;
    mul.lo.u32 %stride, %ncta, %nt;
    shl.b32 %idx, %gid, 2;
    shl.b32 %stride, %stride, 2;

    mov.f32 %acc, 0f00000000;
    mov.u32 %nf, 0;
L_SQ_LOOP:
    setp.ge.u32 %p0, %idx, %n;
    @%p0 bra L_SQ_DONE;
    mul.wide.u32 %off, %idx, 2;
    add.u64 %addr, %pg, %off;
    ld.global.v2.u32 {%u0, %u1}, [%addr];
    mov.b32 {%h0, %h1}, %u0;
    mov.b32 {%h2, %h3}, %u1;
    cvt.f32.f16 %f0, %h0;
    cvt.f32.f16 %f1, %h1;
    cvt.f32.f16 %f2, %h2;
    cvt.f32.f16 %f3, %h3;
    abs.f32 %tmp, %f0; setp.le.f32 %p1, %tmp, 0f477fe000; @!%p1 mov.u32 %nf, 1;
    abs.f32 %tmp, %f1; setp.le.f32 %p1, %tmp, 0f477fe000; @!%p1 mov.u32 %nf, 1;
    abs.f32 %tmp, %f2; setp.le.f32 %p1, %tmp, 0f477fe000; @!%p1 mov.u32 %nf, 1;
    abs.f32 %tmp, %f3; setp.le.f32 %p1, %tmp, 0f477fe000; @!%p1 mov.u32 %nf, 1;
    fma.rn.f32 %acc, %f0, %f0, %acc;
    fma.rn.f32 %acc, %f1, %f1, %acc;
    fma.rn.f32 %acc, %f2, %f2, %acc;
    fma.rn.f32 %acc, %f3, %f3, %acc;
    add.u32 %idx, %idx, %stride;
    bra L_SQ_LOOP;

L_SQ_DONE:
    setp.ne.u32 %p0, %nf, 0;
    @%p0 atom.global.or.b32 %old_u, [%pnf], 1;

    shfl.sync.bfly.b32 %tmp, %acc, 16, 31, 0xffffffff; add.rn.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 8, 31, 0xffffffff;  add.rn.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 4, 31, 0xffffffff;  add.rn.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 2, 31, 0xffffffff;  add.rn.f32 %acc, %acc, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc, 1, 31, 0xffffffff;  add.rn.f32 %acc, %acc, %tmp;

    mov.u32 %sh_base, sh_sq;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 shl.b32 %sh_a, %warp, 2;
    @%p0 add.u32 %sh_a, %sh_base, %sh_a;
    @%p0 st.shared.f32 [%sh_a], %acc;
    bar.sync 0;

    setp.eq.u32 %p0, %rtid, 0;
    @!%p0 ret;
    ld.shared.f32 %acc, [%sh_base];
    ld.shared.f32 %tmp, [%sh_base + 4];  add.rn.f32 %acc, %acc, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 8];  add.rn.f32 %acc, %acc, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 12]; add.rn.f32 %acc, %acc, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 16]; add.rn.f32 %acc, %acc, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 20]; add.rn.f32 %acc, %acc, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 24]; add.rn.f32 %acc, %acc, %tmp;
    ld.shared.f32 %tmp, [%sh_base + 28]; add.rn.f32 %acc, %acc, %tmp;
    atom.global.add.f32 %old_f, [%psq], %acc;
    ret;
}"""


def emit_pack_int4_sm75() -> str:
    lines = ["""
.visible .entry rattle_clb_pack_int4_sm75(
    .param .u64 p_out, .param .u64 p_w, .param .u64 p_a,
    .param .f32 p_inv_sc, .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %rtid, %cta, %nt, %gid, %idx, %n, %packed, %nib;
    .reg .s32 %qi;
    .reg .u64 %po, %pw, %pa, %off4, %off32, %addr;
    .reg .f32 %inv_sc, %df, %qf;
    .reg .f32 %w0, %w1, %w2, %w3, %w4, %w5, %w6, %w7;
    .reg .f32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7;
    ld.param.u64 %po, [p_out]; ld.param.u64 %pw, [p_w]; ld.param.u64 %pa, [p_a];
    ld.param.f32 %inv_sc, [p_inv_sc]; ld.param.u32 %n, [p_n];
    mov.u32 %rtid, %tid.x; mov.u32 %cta, %ctaid.x; mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid;
    shl.b32 %idx, %gid, 3;
    setp.ge.u32 %p0, %idx, %n; @%p0 ret;
    mul.wide.u32 %off32, %idx, 4;
    add.u64 %addr, %pw, %off32;
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    ld.global.v4.f32 {%w4, %w5, %w6, %w7}, [%addr + 16];
    add.u64 %addr, %pa, %off32;
    ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%addr];
    ld.global.v4.f32 {%a4, %a5, %a6, %a7}, [%addr + 16];
    mov.u32 %packed, 0;"""]
    for i in range(8):
        shift = i * 4
        lines.append(f"    sub.rn.f32 %df, %w{i}, %a{i}; mul.rn.f32 %qf, %df, %inv_sc;")
        lines.append("    cvt.rni.s32.f32 %qi, %qf; max.s32 %qi, %qi, -8; min.s32 %qi, %qi, 7; add.s32 %qi, %qi, 8;")
        lines.append("    and.b32 %nib, %qi, 15;")
        if shift > 0:
            lines.append(f"    shl.b32 %nib, %nib, {shift};")
        lines.append("    or.b32 %packed, %packed, %nib;")
    lines.append("""    mul.wide.u32 %off4, %gid, 4;
    add.u64 %addr, %po, %off4;
    st.global.u32 [%addr], %packed;
    ret;
}""")
    return "\n".join(lines)


def emit_inv_edm_sm75() -> str:
    return """
.visible .entry rattle_clb_inv_edm_weight_sm75(
    .param .u64 p_out, .param .u64 p_t, .param .f32 p_csq, .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %rtid, %cta, %nt, %gid, %n;
    .reg .u64 %po, %pt, %off, %addr;
    .reg .f32 %t, %one_m_t, %u, %csq, %den, %w;
    ld.param.u64 %po, [p_out]; ld.param.u64 %pt, [p_t];
    ld.param.f32 %csq, [p_csq]; ld.param.u32 %n, [p_n];
    mov.u32 %rtid, %tid.x; mov.u32 %cta, %ctaid.x; mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid;
    setp.ge.u32 %p0, %gid, %n; @%p0 ret;
    mul.wide.u32 %off, %gid, 4;
    add.u64 %addr, %pt, %off; ld.global.f32 %t, [%addr];
    max.f32 %t, %t, 0f3c23d70a;
    min.f32 %t, %t, 0f3f7d70a4;
    sub.rn.f32 %one_m_t, 0f3f800000, %t;
    mul.rn.f32 %u, %t, %one_m_t;
    add.rn.f32 %den, %u, %csq;
    div.rn.f32 %w, %u, %den;
    add.u64 %addr, %po, %off; st.global.f32 [%addr], %w;
    ret;
}"""


def main() -> None:
    rt_path = OUT_DIR / "rattle_vast_sm75_train.rt"
    ptx_path = OUT_DIR / "rattle_vast_sm75_train.ptx"
    cubin_path = OUT_DIR / "rattle_vast_sm75_train.sm75.cubin"
    rt_path.write_text(RT_CONTRACTS, encoding="utf-8")

    ptx = "\n".join([
        ".version 7.5",
        ".target sm_75",
        ".address_size 64",
        emit_fp16_to_fp32_transpose(),
        emit_fp16_to_fp32_qkv_transpose(),
        emit_fp16_to_fp32_vec4(),
        emit_bias_relu_f32(),
        emit_bias_relu_bwd_f32(),
        emit_ln_adaln_f32(),
        emit_resgate_f32(),
        emit_elr_adaptive_delta_f32(),
        emit_grad_sqnorm_f16(),
        emit_pack_int4_sm75(),
        emit_inv_edm_sm75(),
    ]) + "\n"
    ptx_path.write_text(ptx, encoding="utf-8")

    proc = subprocess.run(
        ["/usr/local/cuda/bin/ptxas", "-arch=sm_75", "-O3", "--verbose", str(ptx_path), "-o", str(cubin_path)],
        capture_output=True, text=True,
    )
    print("=== PTXAS --VERBOSE ===")
    print(proc.stderr)
    assert proc.returncode == 0, f"ptxas failed rc={proc.returncode}"

    spills = re.findall(r"(\d+) bytes spill", proc.stderr)
    stacks = re.findall(r"(\d+) bytes stack frame", proc.stderr)
    assert all(int(x) == 0 for x in spills), f"Non-zero spills detected: {spills}"
    assert all(int(x) == 0 for x in stacks), f"Non-zero stack frame detected: {stacks}"

    _ = torch.empty(1, device="cuda")
    libcuda = C.CDLL("libcuda.so.1")
    raw = cubin_path.read_bytes()
    buf = C.create_string_buffer(raw, len(raw))
    mod = C.c_void_p()
    assert libcuda.cuModuleLoadData(C.byref(mod), C.cast(buf, C.c_void_p)) == 0

    KERNELS = [
        "rattle_vg_fp16_to_fp32_transpose_sm75",
        "rattle_vg_fp16_to_fp32_qkv_transpose_sm75",
        "rattle_vg_fp16_to_fp32_vec4_sm75",
        "rattle_vg_bias_relu_f32_sm75",
        "rattle_vg_bias_relu_bwd_f32_sm75",
        "rattle_vg_ln_adaln_f32_sm75",
        "rattle_vg_resgate_f32_sm75",
        "rattle_vg_elr_adaptive_delta_f32_sm75",
        "rattle_vg_grad_sqnorm_f16_sm75",
        "rattle_clb_pack_int4_sm75",
        "rattle_clb_inv_edm_weight_sm75",
    ]
    fns = {}
    for k in KERNELS:
        fn = C.c_void_p()
        assert libcuda.cuModuleGetFunction(C.byref(fn), mod, k.encode()) == 0, f"missing {k}"
        fns[k] = fn

    def launch(name, gx, gy, gz, bx, by, bz, args):
        arr = (C.c_void_p * len(args))(*[C.addressof(a) for a in args])
        st = C.c_void_p(int(torch.cuda.current_stream().cuda_stream))
        assert libcuda.cuLaunchKernel(fns[name], gx, gy, gz, bx, by, bz, 0, st, arr, None) == 0

    max_errs = {k: 0.0 for k in KERNELS}
    for seed in (7, 42, 1337):
        torch.manual_seed(seed)
        w = torch.randn(4096, 1024, device="cuda", dtype=torch.float16)
        out = torch.empty(1024, 4096, device="cuda", dtype=torch.float32)
        launch("rattle_vg_fp16_to_fp32_transpose_sm75", 1024//32, 4096//32, 1, 32, 8, 1, [
            C.c_uint64(out.data_ptr()), C.c_uint64(w.data_ptr()), C.c_uint32(4096), C.c_uint32(1024)
        ])
        max_errs["rattle_vg_fp16_to_fp32_transpose_sm75"] = max(max_errs["rattle_vg_fp16_to_fp32_transpose_sm75"], float((out - w.float().t()).abs().max().item()))

        wq = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
        wk = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
        wv = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
        oqkv = torch.empty(1024, 3072, device="cuda", dtype=torch.float32)
        launch("rattle_vg_fp16_to_fp32_qkv_transpose_sm75", 1024//32, 1024//32, 3, 32, 8, 1, [
            C.c_uint64(oqkv.data_ptr()), C.c_uint64(wq.data_ptr()), C.c_uint64(wk.data_ptr()), C.c_uint64(wv.data_ptr()), C.c_uint32(1024), C.c_uint32(1024)
        ])
        ref_qkv = torch.cat([wq.float().t(), wk.float().t(), wv.float().t()], dim=1)
        max_errs["rattle_vg_fp16_to_fp32_qkv_transpose_sm75"] = max(max_errs["rattle_vg_fp16_to_fp32_qkv_transpose_sm75"], float((oqkv - ref_qkv).abs().max().item()))

        ov4 = torch.empty(4096, 1024, device="cuda", dtype=torch.float32)
        launch("rattle_vg_fp16_to_fp32_vec4_sm75", (w.numel()//4 + 255)//256, 1, 1, 256, 1, 1, [
            C.c_uint64(ov4.data_ptr()), C.c_uint64(w.data_ptr()), C.c_uint32(w.numel())
        ])
        max_errs["rattle_vg_fp16_to_fp32_vec4_sm75"] = max(max_errs["rattle_vg_fp16_to_fp32_vec4_sm75"], float((ov4 - w.float()).abs().max().item()))

        inp = torch.randn(1024, 4096, device="cuda", dtype=torch.float32)
        bias = torch.randn(4096, device="cuda", dtype=torch.float32)
        ob = torch.empty_like(inp)
        launch("rattle_vg_bias_relu_f32_sm75", (inp.numel()//4 + 255)//256, 1, 1, 256, 1, 1, [
            C.c_uint64(ob.data_ptr()), C.c_uint64(inp.data_ptr()), C.c_uint64(bias.data_ptr()), C.c_uint32(1024), C.c_uint32(4096)
        ])
        max_errs["rattle_vg_bias_relu_f32_sm75"] = max(max_errs["rattle_vg_bias_relu_f32_sm75"], float((ob - F.relu(inp + bias)).abs().max().item()))

        go = torch.randn_like(inp)
        gi = torch.empty_like(inp)
        launch("rattle_vg_bias_relu_bwd_f32_sm75", (inp.numel()//4 + 255)//256, 1, 1, 256, 1, 1, [
            C.c_uint64(gi.data_ptr()), C.c_uint64(go.data_ptr()), C.c_uint64(ob.data_ptr()), C.c_uint32(inp.numel())
        ])
        max_errs["rattle_vg_bias_relu_bwd_f32_sm75"] = max(max_errs["rattle_vg_bias_relu_bwd_f32_sm75"], float((gi - go * (ob > 0).float()).abs().max().item()))

        x = torch.randn(2, 512, 1024, device="cuda", dtype=torch.float32)
        lnw = torch.randn(1024, device="cuda", dtype=torch.float32)
        lnb = torch.randn(1024, device="cuda", dtype=torch.float32)
        s = torch.randn(2, 1, 1024, device="cuda", dtype=torch.float32)
        b = torch.randn(2, 1, 1024, device="cuda", dtype=torch.float32)
        oln = torch.empty_like(x)
        xn = torch.empty_like(x)
        rstd = torch.empty(1024, device="cuda", dtype=torch.float32)
        launch("rattle_vg_ln_adaln_f32_sm75", 1024, 1, 1, 256, 1, 1, [
            C.c_uint64(oln.data_ptr()), C.c_uint64(xn.data_ptr()), C.c_uint64(rstd.data_ptr()),
            C.c_uint64(x.data_ptr()), C.c_uint64(lnw.data_ptr()), C.c_uint64(lnb.data_ptr()),
            C.c_uint64(s.data_ptr()), C.c_uint64(b.data_ptr()), C.c_uint32(1024), C.c_uint32(512), C.c_uint32(1)
        ])
        ref_ln = F.layer_norm(x, (1024,), lnw, lnb, 1e-5) * s + b
        max_errs["rattle_vg_ln_adaln_f32_sm75"] = max(max_errs["rattle_vg_ln_adaln_f32_sm75"], float((oln - ref_ln).abs().max().item()))

        sub = torch.randn_like(x)
        rg = torch.randn(2, 1, 1024, device="cuda", dtype=torch.float32)
        org = torch.empty_like(x)
        launch("rattle_vg_resgate_f32_sm75", (x.numel()//4 + 255)//256, 1, 1, 256, 1, 1, [
            C.c_uint64(org.data_ptr()), C.c_uint64(x.data_ptr()), C.c_uint64(sub.data_ptr()), C.c_uint64(rg.data_ptr()),
            C.c_uint32(1024), C.c_uint32(1024), C.c_uint32(512), C.c_uint32(1)
        ])
        max_errs["rattle_vg_resgate_f32_sm75"] = max(max_errs["rattle_vg_resgate_f32_sm75"], float((org - (x + rg * sub)).abs().max().item()))

        gl = torch.randn_like(x)
        alp = F.softplus(torch.randn(1024, device="cuda", dtype=torch.float32))
        eg = torch.randn(2, 1, 1024, device="cuda", dtype=torch.float32)
        oad = torch.empty_like(x)
        for isf in (0, 1):
            launch("rattle_vg_elr_adaptive_delta_f32_sm75", (x.numel()//4 + 255)//256, 1, 1, 256, 1, 1, [
                C.c_uint64(oad.data_ptr()), C.c_uint64(x.data_ptr()), C.c_uint64(sub.data_ptr()),
                C.c_uint64(gl.data_ptr()), C.c_uint64(alp.data_ptr()), C.c_uint64(eg.data_ptr()),
                C.c_uint32(1024), C.c_uint32(1024), C.c_uint32(512), C.c_uint32(1), C.c_uint32(isf)
            ])
            beta = torch.sigmoid(gl) * alp.view(1, 1, 1024)
            ref_ad = (sub + eg * (beta - 1.0) * (sub - x)) if isf else (x + eg * beta * (sub - x))
            max_errs["rattle_vg_elr_adaptive_delta_f32_sm75"] = max(max_errs["rattle_vg_elr_adaptive_delta_f32_sm75"], float((oad - ref_ad).abs().max().item()))

        g16 = torch.randn(4096 * 1024, device="cuda", dtype=torch.float16) * 0.1
        sq_out = torch.zeros(1, device="cuda", dtype=torch.float32)
        nf_out = torch.zeros(1, device="cuda", dtype=torch.int32)
        launch("rattle_vg_grad_sqnorm_f16_sm75", 256, 1, 1, 256, 1, 1, [
            C.c_uint64(sq_out.data_ptr()), C.c_uint64(nf_out.data_ptr()), C.c_uint64(g16.data_ptr()), C.c_uint32(g16.numel())
        ])
        ref_sq = float(g16.float().square().sum().item())
        rel_err = abs(float(sq_out.item()) - ref_sq) / max(ref_sq, 1e-6)
        assert int(nf_out.item()) == 0
        max_errs["rattle_vg_grad_sqnorm_f16_sm75"] = max(max_errs["rattle_vg_grad_sqnorm_f16_sm75"], rel_err)
        g16_nan = g16.clone()
        g16_nan[12345] = float("nan")
        nf_out.zero_()
        launch("rattle_vg_grad_sqnorm_f16_sm75", 256, 1, 1, 256, 1, 1, [
            C.c_uint64(sq_out.data_ptr()), C.c_uint64(nf_out.data_ptr()), C.c_uint64(g16_nan.data_ptr()), C.c_uint32(g16_nan.numel())
        ])
        assert int(nf_out.item()) == 1, "NaN not detected!"

        wf = torch.randn(65536, device="cuda", dtype=torch.float32)
        af = wf - 0.005 * torch.randn(65536, device="cuda", dtype=torch.float32)
        dl = wf - af
        inv_sc = 1.0 / max(float(dl.abs().max().item()) / 7.0, 1e-12)
        oq = torch.empty(32768, device="cuda", dtype=torch.uint8)
        launch("rattle_clb_pack_int4_sm75", (65536//8 + 255)//256, 1, 1, 256, 1, 1, [
            C.c_uint64(oq.data_ptr()), C.c_uint64(wf.data_ptr()), C.c_uint64(af.data_ptr()), C.c_float(inv_sc), C.c_uint32(65536)
        ])
        qr = torch.round(dl * inv_sc).clamp(-8, 7).to(torch.int32) + 8
        qref = qr[0::2].to(torch.uint8) | (qr[1::2].to(torch.uint8) << 4)
        assert bool((oq == qref).all().item())

        tin = torch.linspace(0.0, 1.0, 256, device="cuda", dtype=torch.float32)
        wout = torch.empty_like(tin)
        launch("rattle_clb_inv_edm_weight_sm75", 1, 1, 1, 256, 1, 1, [
            C.c_uint64(wout.data_ptr()), C.c_uint64(tin.data_ptr()), C.c_float(0.0625), C.c_uint32(256)
        ])
        tc = tin.clamp(0.01, 0.99); u = tc * (1.0 - tc); wref = u / (u + 0.0625)
        max_errs["rattle_clb_inv_edm_weight_sm75"] = max(max_errs["rattle_clb_inv_edm_weight_sm75"], float((wout - wref).abs().max().item()))

    torch.cuda.synchronize()
    print("=== 3-SEED SILICON PARITY MAX ERRORS ===")
    for k, v in max_errs.items():
        print(f"  {k:44s}: {v:.2e}")
        assert v < 1e-4, f"Parity failed for {k}: {v}"

    w = torch.randn(4096, 1024, device="cuda", dtype=torch.float16)
    out = torch.empty(1024, 4096, device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        launch("rattle_vg_fp16_to_fp32_transpose_sm75", 1024//32, 4096//32, 1, 32, 8, 1, [
            C.c_uint64(out.data_ptr()), C.c_uint64(w.data_ptr()), C.c_uint32(4096), C.c_uint32(1024)
        ])
    torch.cuda.synchronize()
    tr_ms = (time.perf_counter() - t0) / 50 * 1000

    x = torch.randn(1024, 1024, device="cuda", dtype=torch.float32)
    lnw = torch.ones(1024, device="cuda"); lnb = torch.zeros(1024, device="cuda")
    s = torch.ones(1, 1024, device="cuda"); b = torch.zeros(1, 1024, device="cuda")
    oln = torch.empty_like(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        launch("rattle_vg_ln_adaln_f32_sm75", 1024, 1, 1, 256, 1, 1, [
            C.c_uint64(oln.data_ptr()), C.c_uint64(0), C.c_uint64(0),
            C.c_uint64(x.data_ptr()), C.c_uint64(lnw.data_ptr()), C.c_uint64(lnb.data_ptr()),
            C.c_uint64(s.data_ptr()), C.c_uint64(b.data_ptr()), C.c_uint32(1024), C.c_uint32(512), C.c_uint32(0)
        ])
    torch.cuda.synchronize()
    ln_ms = (time.perf_counter() - t0) / 50 * 1000

    print(f"Silicon bench: transpose(4096x1024)={tr_ms:.3f}ms, ln_adaln(1024x1024)={ln_ms:.3f}ms")

    receipt = {
        "schema": "sg.rattle.vast-sm75-train.v1",
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "arch": "sm_75",
        "device": torch.cuda.get_device_name(0),
        "cubin": str(cubin_path),
        "cubin_bytes": cubin_path.stat().st_size,
        "cubin_sha256": hashlib.sha256(raw).hexdigest(),
        "ptx_sha256": hashlib.sha256(ptx_path.read_bytes()).hexdigest(),
        "rt_sha256": hashlib.sha256(rt_path.read_bytes()).hexdigest(),
        "spills": 0,
        "stack_frames": 0,
        "kernels": KERNELS,
        "silicon_3seed_max_err": max_errs,
        "bench_transpose_4096x1024_ms": round(tr_ms, 4),
        "bench_ln_adaln_1024x1024_ms": round(ln_ms, 4),
    }
    (OUT_DIR / "rattle_vast_sm75_train_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print("SM75_TRAIN_RECEIPT_OK:", json.dumps(receipt))


if __name__ == "__main__":
    main()
