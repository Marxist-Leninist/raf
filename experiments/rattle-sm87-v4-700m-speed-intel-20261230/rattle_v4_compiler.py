#!/usr/bin/env python3
"""Rattle SM87 v4 PTX/CUBIN Compiler for AGILLM-3 700M Training & Inference."""
import hashlib, json, re, subprocess
from pathlib import Path
from emit_train import emit_vpad, emit_vunpad, emit_fused_bias_relu, emit_fused_relu_bwd
from emit_infer import emit_w8a16_gemv, emit_decode_attn, emit_layernorm_1024

ROOT = Path(__file__).resolve().parent
RT_PATH = ROOT / "rattle_v4_kernels.rt"
PTX_PATH = ROOT / "rattle_sm87_v4_all.ptx"
CUBIN_PATH = ROOT / "rattle_sm87_v4_all.sm87.cubin"
BUILD_JSON = ROOT / "build_v4.json"

KERNEL_RE = re.compile(
    r"#\[target\(([^)]+)\)\]\s*#\[vec\((\d+),\s*(\w+)\)\]\s*"
    r"gpu\s+fn\s+(\w+)\s*\(([^)]*)\)\s*requires\s*\{([^}]*)\}\s*ensures\s*\{([^}]*)\}\s*\{([^}]*)\}",
    re.S,
)

SPEC = {
    "rattle_sm87_vpad64_to_128_bf16": (
        "8", "bf16", "out:*mutbf16,v:*constbf16,n_rows:u32",
        "aligned16(out,v)&&n_rows>0&&n_rows<=4194304",
        "vpad64_to_128_bf16x8(out,v,n_rows);",
    ),
    "rattle_sm87_vunpad128_to_64_bf16": (
        "8", "bf16", "out:*mutbf16,z:*constbf16,n_rows:u32",
        "aligned16(out,z)&&n_rows>0&&n_rows<=4194304",
        "vunpad128_to_64_bf16x8(out,z,n_rows);",
    ),
    "rattle_sm87_fused_bias_relu_bf16": (
        "8", "bf16", "out:*mutbf16,x:*constbf16,bias:*constbf16,d:u32,n:u32",
        "aligned16(out,x,bias)&&d>0&&d%8==0&&n%8==0&&n<=268435456",
        "fused_bias_relu_bf16x8(out,x,bias,d,n);",
    ),
    "rattle_sm87_fused_relu_bwd_bf16": (
        "8", "bf16", "dx:*mutbf16,dy:*constbf16,y:*constbf16,n:u32",
        "aligned16(dx,dy,y)&&n%8==0&&n<=268435456",
        "fused_relu_bwd_bf16x8(dx,dy,y,n);",
    ),
    "rattle_sm87_w8a16_gemv_bf16": (
        "16", "s8", "out:*mutbf16,w_i8:*consts8,scale:*constf32,bias:*constbf16,x:*constbf16,has_bias:u32,m:u32,k:u32",
        "aligned16(w_i8,x)&&m>0&&k>0&&k%512==0&&k<=4096",
        "w8a16_gemv_warp16(out,w_i8,scale,bias,x,has_bias,m,k);",
    ),
    "rattle_sm87_w8a16_gemv_relu_bf16": (
        "16", "s8", "out:*mutbf16,w_i8:*consts8,scale:*constf32,bias:*constbf16,x:*constbf16,m:u32,k:u32",
        "aligned16(w_i8,x)&&m>0&&k>0&&k%512==0&&k<=4096",
        "w8a16_gemv_relu_warp16(out,w_i8,scale,bias,x,m,k);",
    ),
    "rattle_sm87_w8a16_gemv_add_bf16": (
        "16", "s8", "out:*mutbf16,w_i8:*consts8,scale:*constf32,bias:*constbf16,x:*constbf16,res:*constbf16,has_bias:u32,m:u32,k:u32",
        "aligned16(w_i8,x)&&m>0&&k>0&&k%512==0&&k<=4096",
        "w8a16_gemv_add_warp16(out,w_i8,scale,bias,x,res,has_bias,m,k);",
    ),
    "rattle_sm87_w8a16_gemv_f32": (
        "16", "s8", "out:*mutf32,w_i8:*consts8,scale:*constf32,bias:*constbf16,x:*constbf16,m:u32,k:u32",
        "aligned16(w_i8,x)&&m>0&&k>0&&k%512==0&&k<=4096",
        "w8a16_gemv_f32_warp16(out,w_i8,scale,bias,x,m,k);",
    ),
    "rattle_sm87_decode_attn_bf16": (
        "1", "bf16", "out:*mutbf16,q:*constbf16,kb:*constbf16,vb:*constbf16,pos_ptr:*constu64,max_kv:u32",
        "aligned16(out,q,kb,vb)&&max_kv>0&&max_kv<=4096",
        "decode_attn_online_128x64(out,q,kb,vb,pos_ptr,max_kv);",
    ),
    "rattle_sm87_layernorm_bf16": (
        "8", "bf16", "out:*mutbf16,x:*constbf16,weight:*constbf16,bias:*constbf16,eps:f32,d:u32",
        "aligned16(out,x,weight,bias)&&d==1024&&eps>0.0",
        "layernorm_1024_bf16x8(out,x,weight,bias,eps,d);",
    ),
}

def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)

def parse_rt(src: str):
    clean = re.sub(r"//[^\n]*", "", src)
    matches = list(KERNEL_RE.finditer(clean))
    if KERNEL_RE.sub("", clean).strip():
        raise ValueError("Unparsed tokens in .rt")
    if len(matches) != len(SPEC):
        raise ValueError(f"Expected {len(SPEC)} kernels, found {len(matches)}")
    seen, parsed = set(), []
    for m in matches:
        target, vec, dtype, name, params, req, ens, body = [x.strip() for x in m.groups()]
        if name not in SPEC or name in seen:
            raise ValueError(f"Bad symbol: {name}")
        seen.add(name)
        ev, ed, ep, er, eb = SPEC[name]
        if target != "sm_87" or vec != ev or dtype != ed:
            raise ValueError(f"Bad target/vec/dtype for {name}")
        if norm(params) != ep or norm(req) != er or not ens or norm(body) != eb:
            raise ValueError(f"Contract/body mismatch for {name}")
        parsed.append({"name": name, "target": target, "vec": int(vec), "dtype": dtype})
    return parsed

def build():
    src = RT_PATH.read_text()
    parsed = parse_rt(src)
    mutants = [
        ("m1_bad_target", "#[target(sm_87)]", "#[target(sm_75)]"),
        ("m2_bad_vec_w8a16", "#[vec(16, s8)]", "#[vec(8, s8)]"),
        ("m3_drop_align", "aligned16(out, v)", "aligned8(out, v)"),
        ("m4_unbounded_k", "k <= 4096", "k <= 65536"),
        ("m5_drop_eps_gt0", "eps > 0.0", "eps >= 0.0"),
        ("m6_wrong_intrinsic", "vpad64_to_128_bf16x8(", "vpad64_to_128_f32("),
        ("m7_swap_args", "dx: *mut bf16, dy: *const bf16", "dy: *const bf16, dx: *mut bf16"),
        ("m8_dup_symbol", "fn rattle_sm87_vunpad128_to_64_bf16", "fn rattle_sm87_vpad64_to_128_bf16"),
    ]
    rejected = []
    for name, a, b in mutants:
        assert a in src
        try: parse_rt(src.replace(a, b, 1))
        except ValueError: rejected.append(name)
        else: raise RuntimeError(f"Accepted mutant {name}")
    ptx = "\n".join([
        ".version 8.5\n.target sm_87\n.address_size 64\n\n.extern .shared .align 16 .f32 smem_x[];\n",
        emit_vpad(), emit_vunpad(), emit_fused_bias_relu(), emit_fused_relu_bwd(),
        emit_w8a16_gemv("rattle_sm87_w8a16_gemv_bf16", "bf16"),
        emit_w8a16_gemv("rattle_sm87_w8a16_gemv_relu_bf16", "relu"),
        emit_w8a16_gemv("rattle_sm87_w8a16_gemv_add_bf16", "add"),
        emit_w8a16_gemv("rattle_sm87_w8a16_gemv_f32", "f32"),
        emit_decode_attn(), emit_layernorm_1024(),
    ])
    PTX_PATH.write_text(ptx)
    proc = subprocess.run(
        ["/usr/local/cuda/bin/ptxas", "-arch=sm_87", "-O3", "-v", str(PTX_PATH), "-o", str(CUBIN_PATH)],
        capture_output=True, text=True, check=True,
    )
    log = (proc.stdout + "\n" + proc.stderr).strip()
    print(log)
    spills = re.findall(r"(\d+)\s+bytes\s+spill\s+(?:stores|loads)", log)
    assert all(int(x) == 0 for x in spills), f"Non-zero spills: {spills}"
    rep = {
        "kernels": [k["name"] for k in parsed], "kernel_count": len(parsed),
        "compiler_mutants_rejected": f"{len(rejected)}/{len(mutants)}", "rejected": rejected,
        "cubin_bytes": CUBIN_PATH.stat().st_size, "spills_zero": True,
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in (RT_PATH, Path(__file__), PTX_PATH, CUBIN_PATH)},
        "ptxas_log": log,
    }
    BUILD_JSON.write_text(json.dumps(rep, indent=2))
    print("BUILD_V4_OK:", rep["kernel_count"], "kernels,", rep["cubin_bytes"], "B, sha:", rep["sha256"][CUBIN_PATH.name][:16])

if __name__ == "__main__":
    build()
