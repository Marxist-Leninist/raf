"""PTX 8.5 SM87 training emitters: V-pad/unpad (FlashAttn-2), Fused Bias+ReLU fwd/bwd."""

def unpack2(w, lo, hi, t0, t1):
    return f"    shl.b32 {t0}, {w}, 16;\n    mov.b32 {lo}, {t0};\n    and.b32 {t1}, {w}, 0xffff0000;\n    mov.b32 {hi}, {t1};\n"

def pack2(lo, hi, dst):
    return f"    cvt.rn.bf16x2.f32 {dst}, {hi}, {lo};\n"

def warp_sum(acc, tmp):
    return "\n".join(
        f"    shfl.sync.bfly.b32 {tmp}, {acc}, {d}, 0x1f, 0xffffffff;\n    add.rn.f32 {acc}, {acc}, {tmp};"
        for d in (16, 8, 4, 2, 1)
    ) + "\n"

def emit_vpad():
    return """.visible .entry rattle_sm87_vpad64_to_128_bf16(
    .param .u64 p_out, .param .u64 p_v, .param .u32 p_nrows
) {
    .reg .pred %p0;
    .reg .u32 %rtid, %cta, %nt, %gid, %nrows, %total, %row, %seg, %col;
    .reg .u64 %out_p, %v_p, %in_off, %col64, %addr;
    .reg .b32 %w<4>, %z0;
    ld.param.u64 %out_p, [p_out]; ld.param.u64 %v_p, [p_v]; ld.param.u32 %nrows, [p_nrows];
    mov.u32 %rtid, %tid.x; mov.u32 %cta, %ctaid.x; mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid; shl.b32 %total, %nrows, 3;
    setp.ge.u32 %p0, %gid, %total; @%p0 ret;
    shr.u32 %row, %gid, 3; and.b32 %seg, %gid, 7; shl.b32 %col, %seg, 4; cvt.u64.u32 %col64, %col;
    mul.wide.u32 %in_off, %row, 128; add.u64 %addr, %v_p, %in_off; add.u64 %addr, %addr, %col64;
    ld.global.v4.u32 {%w0, %w1, %w2, %w3}, [%addr];
    mul.wide.u32 %in_off, %row, 256; add.u64 %addr, %out_p, %in_off; add.u64 %addr, %addr, %col64;
    st.global.v4.u32 [%addr], {%w0, %w1, %w2, %w3};
    mov.b32 %z0, 0;
    st.global.v4.u32 [%addr + 128], {%z0, %z0, %z0, %z0};
    ret;
}
"""

def emit_vunpad():
    return """.visible .entry rattle_sm87_vunpad128_to_64_bf16(
    .param .u64 p_out, .param .u64 p_z, .param .u32 p_nrows
) {
    .reg .pred %p0;
    .reg .u32 %rtid, %cta, %nt, %gid, %nrows, %total, %row, %seg, %col;
    .reg .u64 %out_p, %z_p, %in_off, %col64, %addr;
    .reg .b32 %w<4>, %z0;
    ld.param.u64 %out_p, [p_out]; ld.param.u64 %z_p, [p_z]; ld.param.u32 %nrows, [p_nrows];
    mov.u32 %rtid, %tid.x; mov.u32 %cta, %ctaid.x; mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid; shl.b32 %total, %nrows, 3;
    setp.ge.u32 %p0, %gid, %total; @%p0 ret;
    shr.u32 %row, %gid, 3; and.b32 %seg, %gid, 7; shl.b32 %col, %seg, 4; cvt.u64.u32 %col64, %col;
    mul.wide.u32 %in_off, %row, 256; add.u64 %addr, %z_p, %in_off; add.u64 %addr, %addr, %col64;
    ld.global.v4.u32 {%w0, %w1, %w2, %w3}, [%addr];
    mul.wide.u32 %in_off, %row, 128; add.u64 %addr, %out_p, %in_off; add.u64 %addr, %addr, %col64;
    st.global.v4.u32 [%addr], {%w0, %w1, %w2, %w3};
    ret;
}
"""

def emit_fused_bias_relu():
    b = [""".visible .entry rattle_sm87_fused_bias_relu_bf16(
    .param .u64 p_out, .param .u64 p_x, .param .u64 p_bias, .param .u32 p_d, .param .u32 p_n
) {
    .reg .pred %p0;
    .reg .u32 %rtid, %cta, %nt, %gid, %idx, %d, %n, %col;
    .reg .u64 %out_p, %x_p, %b_p, %off, %boff, %addr;
    .reg .b32 %xw<4>, %bw<4>, %ow<4>, %t0, %t1;
    .reg .f32 %fx0, %fx1, %fb0, %fb1;
    ld.param.u64 %out_p, [p_out]; ld.param.u64 %x_p, [p_x]; ld.param.u64 %b_p, [p_bias];
    ld.param.u32 %d, [p_d]; ld.param.u32 %n, [p_n];
    mov.u32 %rtid, %tid.x; mov.u32 %cta, %ctaid.x; mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid; shl.b32 %idx, %gid, 3;
    setp.ge.u32 %p0, %idx, %n; @%p0 ret;
    rem.u32 %col, %idx, %d; mul.wide.u32 %off, %idx, 2; mul.wide.u32 %boff, %col, 2;
    add.u64 %addr, %x_p, %off; ld.global.v4.u32 {%xw0, %xw1, %xw2, %xw3}, [%addr];
    add.u64 %addr, %b_p, %boff; ld.global.v4.u32 {%bw0, %bw1, %bw2, %bw3}, [%addr];"""]
    for i in range(4):
        b.append(unpack2(f"%xw{i}", "%fx0", "%fx1", "%t0", "%t1").rstrip())
        b.append(unpack2(f"%bw{i}", "%fb0", "%fb1", "%t0", "%t1").rstrip())
        b.append("    add.rn.f32 %fx0, %fx0, %fb0; max.f32 %fx0, %fx0, 0f00000000;")
        b.append("    add.rn.f32 %fx1, %fx1, %fb1; max.f32 %fx1, %fx1, 0f00000000;")
        b.append(pack2("%fx0", "%fx1", f"%ow{i}").rstrip())
    b.append("    add.u64 %addr, %out_p, %off; st.global.v4.u32 [%addr], {%ow0, %ow1, %ow2, %ow3};\n    ret;\n}")
    return "\n".join(b) + "\n"

def emit_fused_relu_bwd():
    b = [""".visible .entry rattle_sm87_fused_relu_bwd_bf16(
    .param .u64 p_dx, .param .u64 p_dy, .param .u64 p_y, .param .u32 p_n
) {
    .reg .pred %p0, %pm0, %pm1;
    .reg .u32 %rtid, %cta, %nt, %gid, %idx, %n;
    .reg .u64 %dx_p, %dy_p, %y_p, %off, %addr;
    .reg .b32 %dyw<4>, %yw<4>, %ow<4>, %t0, %t1;
    .reg .f32 %fd0, %fd1, %fy0, %fy1;
    ld.param.u64 %dx_p, [p_dx]; ld.param.u64 %dy_p, [p_dy]; ld.param.u64 %y_p, [p_y]; ld.param.u32 %n, [p_n];
    mov.u32 %rtid, %tid.x; mov.u32 %cta, %ctaid.x; mov.u32 %nt, %ntid.x;
    mad.lo.u32 %gid, %cta, %nt, %rtid; shl.b32 %idx, %gid, 3;
    setp.ge.u32 %p0, %idx, %n; @%p0 ret;
    mul.wide.u32 %off, %idx, 2;
    add.u64 %addr, %dy_p, %off; ld.global.v4.u32 {%dyw0, %dyw1, %dyw2, %dyw3}, [%addr];
    add.u64 %addr, %y_p, %off; ld.global.v4.u32 {%yw0, %yw1, %yw2, %yw3}, [%addr];"""]
    for i in range(4):
        b.append(unpack2(f"%dyw{i}", "%fd0", "%fd1", "%t0", "%t1").rstrip())
        b.append(unpack2(f"%yw{i}", "%fy0", "%fy1", "%t0", "%t1").rstrip())
        b.append("    setp.gt.f32 %pm0, %fy0, 0f00000000; selp.f32 %fd0, %fd0, 0f00000000, %pm0;")
        b.append("    setp.gt.f32 %pm1, %fy1, 0f00000000; selp.f32 %fd1, %fd1, 0f00000000, %pm1;")
        b.append(pack2("%fd0", "%fd1", f"%ow{i}").rstrip())
    b.append("    add.u64 %addr, %dx_p, %off; st.global.v4.u32 [%addr], {%ow0, %ow1, %ow2, %ow3};\n    ret;\n}")
    return "\n".join(b) + "\n"
