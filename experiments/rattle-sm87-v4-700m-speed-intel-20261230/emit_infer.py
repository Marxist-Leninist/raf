"""PTX 8.5 SM87 inference emitters: W8A16 GEMV (plain/ReLU/add/f32), Decode-Attn, LayerNorm."""
from emit_train import unpack2, pack2, warp_sum

def emit_w8a16_gemv(name, mode):
    pmap = {
        "bf16": ".param .u64 p_out, .param .u64 p_w, .param .u64 p_scale, .param .u64 p_bias, .param .u64 p_x, .param .u32 p_has_bias, .param .u32 p_m, .param .u32 p_k",
        "relu": ".param .u64 p_out, .param .u64 p_w, .param .u64 p_scale, .param .u64 p_bias, .param .u64 p_x, .param .u32 p_m, .param .u32 p_k",
        "add":  ".param .u64 p_out, .param .u64 p_w, .param .u64 p_scale, .param .u64 p_bias, .param .u64 p_x, .param .u64 p_res, .param .u32 p_has_bias, .param .u32 p_m, .param .u32 p_k",
        "f32":  ".param .u64 p_out, .param .u64 p_w, .param .u64 p_scale, .param .u64 p_bias, .param .u64 p_x, .param .u32 p_m, .param .u32 p_k",
    }
    lbl = mode.upper()
    L = [
        f".visible .entry {name}(\n    {pmap[mode]}\n) {{",
        "    .reg .pred %p0, %pb;",
        "    .reg .u16 %h0;",
        "    .reg .u32 %rtid, %cta, %lane, %warp, %row, %m, %k, %has_b, %c, %sm_base, %sm_ptr, %sm_off;",
        "    .reg .s32 %b<4>;",
        "    .reg .u64 %out_p, %w_p, %sc_p, %bias_p, %x_p, %res_p, %off, %row_p, %addr;",
        "    .reg .b32 %xw<4>, %iw<4>, %t0, %t1;",
        "    .reg .f32 %fx<8>, %x<4>, %wf<4>, %acc<4>, %tmp, %sc, %fb, %fres;",
        "    ld.param.u64 %out_p, [p_out]; ld.param.u64 %w_p, [p_w];",
        "    ld.param.u64 %sc_p, [p_scale]; ld.param.u64 %bias_p, [p_bias]; ld.param.u64 %x_p, [p_x];",
    ]
    if mode == "add": L.append("    ld.param.u64 %res_p, [p_res];")
    if mode in ("bf16", "add"): L.append("    ld.param.u32 %has_b, [p_has_bias];")
    L.extend([
        "    ld.param.u32 %m, [p_m]; ld.param.u32 %k, [p_k];",
        "    mov.u32 %rtid, %tid.x; mov.u32 %cta, %ctaid.x; mov.u32 %sm_base, smem_x;",
        "    shl.b32 %c, %rtid, 3;",
        f"LOADX_{lbl}:",
        f"    setp.ge.u32 %p0, %c, %k; @%p0 bra SYNCX_{lbl};",
        "    mul.wide.u32 %off, %c, 2; add.u64 %addr, %x_p, %off;",
        "    ld.global.v4.u32 {%xw0, %xw1, %xw2, %xw3}, [%addr];",
    ])
    for i in range(4):
        L.append(unpack2(f"%xw{i}", f"%fx{2*i}", f"%fx{2*i+1}", "%t0", "%t1").rstrip())
    L.extend([
        "    shl.b32 %sm_off, %c, 2; add.u32 %sm_ptr, %sm_base, %sm_off;",
        "    st.shared.v4.f32 [%sm_ptr], {%fx0, %fx1, %fx2, %fx3};",
        "    st.shared.v4.f32 [%sm_ptr + 16], {%fx4, %fx5, %fx6, %fx7};",
        f"    add.u32 %c, %c, 1024; bra LOADX_{lbl};",
        f"SYNCX_{lbl}:\n    bar.sync 0;",
        "    and.b32 %lane, %rtid, 31; shr.u32 %warp, %rtid, 5;",
        "    shl.b32 %row, %cta, 2; add.u32 %row, %row, %warp;",
        f"    setp.ge.u32 %p0, %row, %m; @%p0 bra DONE_{lbl};",
        "    mul.wide.u32 %off, %row, %k; add.u64 %row_p, %w_p, %off;",
        "    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000; mov.f32 %acc2, 0f00000000; mov.f32 %acc3, 0f00000000;",
        "    shl.b32 %c, %lane, 4;",
        f"DOT_{lbl}:",
        f"    setp.ge.u32 %p0, %c, %k; @%p0 bra RED_{lbl};",
        "    cvt.u64.u32 %off, %c; add.u64 %addr, %row_p, %off;",
        "    ld.global.v4.u32 {%iw0, %iw1, %iw2, %iw3}, [%addr];",
        "    shl.b32 %sm_off, %c, 2; add.u32 %sm_ptr, %sm_base, %sm_off;",
    ])
    for j in range(4):
        L.append(f"    ld.shared.v4.f32 {{%x0, %x1, %x2, %x3}}, [%sm_ptr + {j*16}];")
        for b_i in range(4):
            L.append(f"    bfe.s32 %b{b_i}, %iw{j}, {b_i*8}, 8; cvt.rn.f32.s32 %wf{b_i}, %b{b_i}; fma.rn.f32 %acc{b_i}, %wf{b_i}, %x{b_i}, %acc{b_i};")
    L.extend([
        f"    add.u32 %c, %c, 512; bra DOT_{lbl};",
        f"RED_{lbl}:",
        "    add.rn.f32 %acc0, %acc0, %acc1; add.rn.f32 %acc2, %acc2, %acc3; add.rn.f32 %acc0, %acc0, %acc2;",
        warp_sum("%acc0", "%tmp").rstrip(),
        f"    setp.ne.u32 %p0, %lane, 0; @%p0 bra DONE_{lbl};",
        "    mul.wide.u32 %off, %row, 4; add.u64 %addr, %sc_p, %off; ld.global.f32 %sc, [%addr];",
        "    mul.rn.f32 %acc0, %acc0, %sc;",
    ])
    if mode in ("bf16", "add"):
        L.extend([
            f"    setp.eq.u32 %pb, %has_b, 0; @%pb bra NB_{lbl};",
            "    mul.wide.u32 %off, %row, 2; add.u64 %addr, %bias_p, %off;",
            "    ld.global.u16 %h0, [%addr]; cvt.u32.u16 %t0, %h0; shl.b32 %t0, %t0, 16; mov.b32 %fb, %t0; add.rn.f32 %acc0, %acc0, %fb;",
            f"NB_{lbl}:",
        ])
    else:
        L.extend([
            "    mul.wide.u32 %off, %row, 2; add.u64 %addr, %bias_p, %off;",
            "    ld.global.u16 %h0, [%addr]; cvt.u32.u16 %t0, %h0; shl.b32 %t0, %t0, 16; mov.b32 %fb, %t0; add.rn.f32 %acc0, %acc0, %fb;",
        ])
    if mode == "relu": L.append("    max.f32 %acc0, %acc0, 0f00000000;")
    elif mode == "add":
        L.extend([
            "    mul.wide.u32 %off, %row, 2; add.u64 %addr, %res_p, %off;",
            "    ld.global.u16 %h0, [%addr]; cvt.u32.u16 %t0, %h0; shl.b32 %t0, %t0, 16; mov.b32 %fres, %t0; add.rn.f32 %acc0, %acc0, %fres;",
        ])
    if mode == "f32":
        L.append("    mul.wide.u32 %off, %row, 4; add.u64 %addr, %out_p, %off; st.global.f32 [%addr], %acc0;")
    else:
        L.append("    cvt.rn.bf16x2.f32 %t0, %acc0, %acc0; cvt.u16.u32 %h0, %t0; mul.wide.u32 %off, %row, 2; add.u64 %addr, %out_p, %off; st.global.u16 [%addr], %h0;")
    L.append(f"DONE_{lbl}:\n    ret;\n}}")
    return "\n".join(L) + "\n"

def emit_decode_attn():
    return """.visible .entry rattle_sm87_decode_attn_bf16(
    .param .u64 p_out, .param .u64 p_q, .param .u64 p_kb, .param .u64 p_vb, .param .u64 p_pos, .param .u32 p_max_kv
) {
    .shared .align 16 .f32 smem_w[4];
    .reg .pred %p0, %p1, %pv, %pf;
    .reg .u16 %h0;
    .reg .u32 %rtid, %h, %lane, %warp, %max_kv, %seq_len, %t, %sm_off, %tmp_u;
    .reg .u64 %out_p, %q_p, %kb_p, %vb_p, %pos_p, %pos64, %k_head, %v_head, %off, %addr;
    .reg .b32 %t0;
    .reg .f32 %qv, %kv, %vv, %prod, %tmp, %w0, %w1, %w2, %w3, %score, %m_cur, %m_new, %l_cur, %d_old, %d_cur, %alpha, %p_cur, %vacc;
    ld.param.u64 %out_p, [p_out]; ld.param.u64 %q_p, [p_q]; ld.param.u64 %kb_p, [p_kb]; ld.param.u64 %vb_p, [p_vb];
    ld.param.u64 %pos_p, [p_pos]; ld.param.u32 %max_kv, [p_max_kv];
    mov.u32 %h, %ctaid.x; mov.u32 %rtid, %tid.x; and.b32 %lane, %rtid, 31; shr.u32 %warp, %rtid, 5;
    ld.global.u64 %pos64, [%pos_p]; cvt.u32.u64 %seq_len, %pos64; add.u32 %seq_len, %seq_len, 1; min.u32 %seq_len, %seq_len, %max_kv;
    mad.lo.u32 %tmp_u, %h, 128, %rtid; mul.wide.u32 %off, %tmp_u, 2; add.u64 %addr, %q_p, %off;
    ld.global.u16 %h0, [%addr]; cvt.u32.u16 %t0, %h0; shl.b32 %t0, %t0, 16; mov.b32 %qv, %t0; mul.rn.f32 %qv, %qv, 0f3e000000;
    mul.lo.u32 %tmp_u, %h, %max_kv;
    mul.wide.u32 %off, %tmp_u, 256; add.u64 %k_head, %kb_p, %off; mul.wide.u32 %off, %rtid, 2; add.u64 %k_head, %k_head, %off;
    mul.wide.u32 %off, %tmp_u, 128; add.u64 %v_head, %vb_p, %off; mul.wide.u32 %off, %rtid, 2; add.u64 %v_head, %v_head, %off;
    mov.f32 %m_cur, 0fff800000; mov.f32 %l_cur, 0f00000000; mov.f32 %vacc, 0f00000000;
    setp.lt.u32 %pv, %rtid, 64; mov.u32 %t, 0;
LOOP_A:
    setp.ge.u32 %p0, %t, %seq_len; @%p0 bra END_A;
    mul.wide.u32 %off, %t, 256; add.u64 %addr, %k_head, %off;
    ld.global.u16 %h0, [%addr]; cvt.u32.u16 %t0, %h0; shl.b32 %t0, %t0, 16; mov.b32 %kv, %t0; mul.rn.f32 %prod, %qv, %kv;
""" + warp_sum("%prod", "%tmp") + """    setp.ne.u32 %p1, %lane, 0; @%p1 bra SA1;
    shl.b32 %sm_off, %warp, 2; mov.u32 %tmp_u, smem_w; add.u32 %sm_off, %tmp_u, %sm_off; st.shared.f32 [%sm_off], %prod;
SA1:
    bar.sync 0;
    ld.shared.f32 %w0, [smem_w+0]; ld.shared.f32 %w1, [smem_w+4]; ld.shared.f32 %w2, [smem_w+8]; ld.shared.f32 %w3, [smem_w+12];
    add.rn.f32 %w0, %w0, %w1; add.rn.f32 %w2, %w2, %w3; add.rn.f32 %score, %w0, %w2;
    setp.eq.u32 %pf, %t, 0;
    @%pf mov.f32 %m_new, %score; @!%pf max.f32 %m_new, %m_cur, %score;
    sub.rn.f32 %d_old, %m_cur, %m_new; mul.rn.f32 %d_old, %d_old, 0f3fb8aa3b; ex2.approx.f32 %alpha, %d_old;
    @%pf mov.f32 %alpha, 0f00000000;
    sub.rn.f32 %d_cur, %score, %m_new; mul.rn.f32 %d_cur, %d_cur, 0f3fb8aa3b; ex2.approx.f32 %p_cur, %d_cur;
    fma.rn.f32 %l_cur, %l_cur, %alpha, %p_cur; mov.f32 %m_cur, %m_new;
    @!%pv bra NA;
    mul.wide.u32 %off, %t, 128; add.u64 %addr, %v_head, %off;
    ld.global.u16 %h0, [%addr]; cvt.u32.u16 %t0, %h0; shl.b32 %t0, %t0, 16; mov.b32 %vv, %t0;
    mul.rn.f32 %vacc, %vacc, %alpha; fma.rn.f32 %vacc, %p_cur, %vv, %vacc;
NA:
    bar.sync 0; add.u32 %t, %t, 1; bra LOOP_A;
END_A:
    @!%pv ret;
    div.rn.f32 %vacc, %vacc, %l_cur;
    cvt.rn.bf16x2.f32 %t0, %vacc, %vacc; cvt.u16.u32 %h0, %t0;
    mad.lo.u32 %tmp_u, %h, 64, %rtid; mul.wide.u32 %off, %tmp_u, 2; add.u64 %addr, %out_p, %off; st.global.u16 [%addr], %h0;
    ret;
}
"""

def emit_layernorm_1024():
    b = [""".visible .entry rattle_sm87_layernorm_bf16(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_w, .param .u64 p_b, .param .f32 p_eps, .param .u32 p_d
) {
    .shared .align 16 .f32 smem_s[4];
    .shared .align 16 .f32 smem_sq[4];
    .reg .pred %p0;
    .reg .u32 %rtid, %lane, %warp, %sm_off, %tmp_u;
    .reg .u64 %out_p, %x_p, %w_p, %b_p, %off, %addr;
    .reg .b32 %xw<4>, %ww<4>, %bw<4>, %ow<4>, %t0, %t1;
    .reg .f32 %fx<8>, %fw0, %fw1, %fb0, %fb1, %s, %sq, %tmp, %w0, %w1, %w2, %w3, %mean, %var, %eps, %inv_std;
    ld.param.u64 %out_p, [p_out]; ld.param.u64 %x_p, [p_x]; ld.param.u64 %w_p, [p_w]; ld.param.u64 %b_p, [p_b]; ld.param.f32 %eps, [p_eps];
    mov.u32 %rtid, %tid.x; and.b32 %lane, %rtid, 31; shr.u32 %warp, %rtid, 5;
    mul.wide.u32 %off, %rtid, 16; add.u64 %addr, %x_p, %off; ld.global.v4.u32 {%xw0, %xw1, %xw2, %xw3}, [%addr];
    mov.f32 %s, 0f00000000; mov.f32 %sq, 0f00000000;"""]
    for i in range(4):
        b.append(unpack2(f"%xw{i}", f"%fx{2*i}", f"%fx{2*i+1}", "%t0", "%t1").rstrip())
        b.append(f"    add.rn.f32 %s, %s, %fx{2*i}; add.rn.f32 %s, %s, %fx{2*i+1};")
        b.append(f"    fma.rn.f32 %sq, %fx{2*i}, %fx{2*i}, %sq; fma.rn.f32 %sq, %fx{2*i+1}, %fx{2*i+1}, %sq;")
    b.append(warp_sum("%s", "%tmp").rstrip())
    b.append(warp_sum("%sq", "%tmp").rstrip())
    b.extend([
        "    setp.ne.u32 %p0, %lane, 0; @%p0 bra SLN;",
        "    shl.b32 %sm_off, %warp, 2; mov.u32 %tmp_u, smem_s; add.u32 %sm_off, %tmp_u, %sm_off; st.shared.f32 [%sm_off], %s;",
        "    shl.b32 %sm_off, %warp, 2; mov.u32 %tmp_u, smem_sq; add.u32 %sm_off, %tmp_u, %sm_off; st.shared.f32 [%sm_off], %sq;",
        "SLN:\n    bar.sync 0;",
        "    ld.shared.f32 %w0, [smem_s+0]; ld.shared.f32 %w1, [smem_s+4]; ld.shared.f32 %w2, [smem_s+8]; ld.shared.f32 %w3, [smem_s+12];",
        "    add.rn.f32 %w0, %w0, %w1; add.rn.f32 %w2, %w2, %w3; add.rn.f32 %mean, %w0, %w2; mul.rn.f32 %mean, %mean, 0f3a800000;",
        "    ld.shared.f32 %w0, [smem_sq+0]; ld.shared.f32 %w1, [smem_sq+4]; ld.shared.f32 %w2, [smem_sq+8]; ld.shared.f32 %w3, [smem_sq+12];",
        "    add.rn.f32 %w0, %w0, %w1; add.rn.f32 %w2, %w2, %w3; add.rn.f32 %var, %w0, %w2; mul.rn.f32 %var, %var, 0f3a800000;",
        "    mul.rn.f32 %tmp, %mean, %mean; sub.rn.f32 %var, %var, %tmp; max.f32 %var, %var, 0f00000000;",
        "    add.rn.f32 %var, %var, %eps; sqrt.rn.f32 %var, %var; rcp.rn.f32 %inv_std, %var;",
        "    add.u64 %addr, %w_p, %off; ld.global.v4.u32 {%ww0, %ww1, %ww2, %ww3}, [%addr];",
        "    add.u64 %addr, %b_p, %off; ld.global.v4.u32 {%bw0, %bw1, %bw2, %bw3}, [%addr];",
    ])
    for i in range(4):
        b.append(unpack2(f"%ww{i}", "%fw0", "%fw1", "%t0", "%t1").rstrip())
        b.append(unpack2(f"%bw{i}", "%fb0", "%fb1", "%t0", "%t1").rstrip())
        b.append(f"    sub.rn.f32 %fx{2*i}, %fx{2*i}, %mean; mul.rn.f32 %fx{2*i}, %fx{2*i}, %inv_std; fma.rn.f32 %fx{2*i}, %fx{2*i}, %fw0, %fb0;")
        b.append(f"    sub.rn.f32 %fx{2*i+1}, %fx{2*i+1}, %mean; mul.rn.f32 %fx{2*i+1}, %fx{2*i+1}, %inv_std; fma.rn.f32 %fx{2*i+1}, %fx{2*i+1}, %fw1, %fb1;")
        b.append(pack2(f"%fx{2*i}", f"%fx{2*i+1}", f"%ow{i}").rstrip())
    b.append("    add.u64 %addr, %out_p, %off; st.global.v4.u32 [%addr], {%ow0, %ow1, %ow2, %ow3};\n    ret;\n}")
    return "\n".join(b) + "\n"
