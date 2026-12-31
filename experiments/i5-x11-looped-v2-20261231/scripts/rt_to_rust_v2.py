#!/usr/bin/env python3
"""
Mechanically strips ONLY Rattle-only proof annotations from the proved Pure-Rattle v2 .rt
sources and compiles the EXACT SAME verified source for Ivy Bridge (x86-64-v2 static musl).
Audits the full disassembly via objdump -d for:
  - 0 SIGILL instructions (AVX2, BMI1 non-tzcnt, BMI2, FMA, AVX-512) across ENTIRE binary
  - 0 LZCNT instructions across ENTIRE binary (silent wrong semantics on Ivy Bridge)
  - 0 TZCNT instructions in crate code
"""
import argparse
import hashlib
import json
import os
import re
import subprocess


def strip_rattle_annotations(src: str) -> str:
    src = re.sub(r"#!\[dialect\([^\)]*\)\]\s*\n?", "", src)
    src = re.sub(r"#!\[targets\([^\)]*\)\]\s*\n?", "", src)
    src = re.sub(r"#\[(total|partial|unconfined)\]\s*\n?", "", src)
    src = re.sub(r"#\[derive\(Drop\)\]\s*\n?", "", src)
    src = re.sub(r"ghost\s*\{[^}]*\}\s*;\s*\n?", "", src)

    out = []
    i = 0
    n = len(src)
    kw_re = re.compile(r"\b(requires|ensures)(?:\s+[A-Za-z0-9_]+)?\s*\{")
    while i < n:
        m = kw_re.search(src, i)
        if not m:
            out.append(src[i:])
            break
        out.append(src[i : m.start()])
        j = m.end() - 1
        depth = 0
        while j < n:
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            j += 1
        while j < n and src[j] in " \t\r\n":
            j += 1
        i = j
    return "".join(out)


def audit_elf(bin_path: str) -> dict:
    out = subprocess.check_output(["objdump", "-d", bin_path], text=True)
    sigill_or_lzcnt_re = re.compile(
        r"\b("
        r"vpbroadcast\w*|vpcmpeq\w*|vpcmpgt\w*|vpmovmskb|vpadd\w*|vpsub\w*|vpxor\w*|vpor\w*|vpand\w*|"
        r"vpsadbw|vpsrl\w*|vpsll\w*|vpsra\w*|vpmax\w*|vpmin\w*|vpmul\w*|vpavg\w*|vpshuf\w*|"
        r"vpack\w*|vpunpck\w*|vperm2i128|vpermd|vpermq|vextracti128|vinserti128|vgather\w*|"
        r"vfmadd\w*|vfmsub\w*|vfnmadd\w*|vfnmsub\w*|"
        r"lzcnt|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|zmm\d+"
        r")\b"
    )
    tzcnt_re = re.compile(r"\btzcnt\b")
    sigill_hits = {}
    tzcnt_crate_hits = {}
    tzcnt_std_hits = {}
    cur_fn = "<unknown>"
    total_insns = 0
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
        if m:
            cur_fn = m.group(1)
            continue
        if "\t" in line:
            parts = line.split("\t")
            if len(parts) >= 3:
                asm = parts[2].strip()
                if asm:
                    total_insns += 1
                    fm = sigill_or_lzcnt_re.search(asm)
                    if fm:
                        sigill_hits.setdefault(cur_fn, set()).add(fm.group(1))
                    if tzcnt_re.search(asm):
                        if "main" in cur_fn or "model" in cur_fn or "x11_proto" in cur_fn or "weights" in cur_fn:
                            tzcnt_crate_hits.setdefault(cur_fn, set()).add("tzcnt")
                        else:
                            tzcnt_std_hits.setdefault(cur_fn, set()).add("tzcnt(rep_bsf)")
    return {
        "binary": bin_path,
        "sha256": hashlib.sha256(open(bin_path, "rb").read()).hexdigest(),
        "size_bytes": os.path.getsize(bin_path),
        "total_disassembled_insns": total_insns,
        "sigill_or_lzcnt_functions": {k: sorted(v) for k, v in sorted(sigill_hits.items())},
        "sigill_or_lzcnt_count": len(sigill_hits),
        "tzcnt_in_crate_functions": {k: sorted(v) for k, v in sorted(tzcnt_crate_hits.items())},
        "tzcnt_in_crate_count": len(tzcnt_crate_hits),
        "tzcnt_in_prebuilt_std_memchr_count": len(tzcnt_std_hits),
        "tzcnt_in_prebuilt_std_memchr": sorted(tzcnt_std_hits.keys()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out_dir, "src"), exist_ok=True)
    for fname in ["main.rt", "model.rt", "weights.rt", "x11_proto.rt"]:
        raw = open(os.path.join(args.src_dir, fname)).read()
        stripped = strip_rattle_annotations(raw)
        open(os.path.join(args.out_dir, "src", fname[:-3] + ".rs"), "w").write(stripped)

    rustc = "/root/.rustup/toolchains/nightly-2026-08-15-x86_64-unknown-linux-gnu/bin/rustc"
    bin_path = os.path.join(args.out_dir, "i5_x11_mamba_display_v2_ivybridge")
    cmd = [
        rustc,
        "--edition=2021",
        "--target=x86_64-unknown-linux-musl",
        "-C", "target-cpu=x86-64-v2",
        "-C", "target-feature=-avx,-avx2,-bmi1,-bmi2,-fma,-lzcnt",
        "-C", "opt-level=2",
        "-C", "panic=abort",
        "-C", "link-arg=-static",
        os.path.join(args.out_dir, "src", "main.rs"),
        "-o", bin_path,
    ]
    subprocess.check_call(cmd)
    stripped_path = bin_path + ".stripped"
    subprocess.check_call(["strip", "-o", stripped_path, bin_path])
    audit = audit_elf(bin_path)
    audit["stripped_binary"] = stripped_path
    audit["stripped_sha256"] = hashlib.sha256(open(stripped_path, "rb").read()).hexdigest()
    audit["stripped_size_bytes"] = os.path.getsize(stripped_path)
    print(
        f"IVYBRIDGE V2 ISA AUDIT: total_insns={audit['total_disassembled_insns']} "
        f"sigill_or_lzcnt={audit['sigill_or_lzcnt_count']} crate_tzcnt={audit['tzcnt_in_crate_count']} "
        f"stripped_bytes={audit['stripped_size_bytes']}"
    )
    assert audit["sigill_or_lzcnt_count"] == 0, f"Forbidden ops: {audit['sigill_or_lzcnt_functions']}"
    assert audit["tzcnt_in_crate_count"] == 0, f"Crate tzcnt: {audit['tzcnt_in_crate_functions']}"
    out = subprocess.check_output([stripped_path, "--self-test"], text=True).strip()
    print("IVYBRIDGE V2 SELF-TEST ON GETH:", out)
    bench = subprocess.check_output([stripped_path, "--benchmark"], text=True).strip()
    print("IVYBRIDGE V2 BENCHMARK ON GETH:", bench)
    with open(os.path.join(args.out_dir, "isa_audit_v2_receipt.json"), "w") as f:
        json.dump(audit, f, indent=2)


if __name__ == "__main__":
    main()
