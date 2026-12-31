#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the jetson_loop_uncollapse source package without requiring GPU or network."""
import ast
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

SECRET_PATTERNS = [
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{20,}"),
]

REQUIRED_SM87_KERNELS = (
    "projected_clamp_loop_gates_master_bf16",
    "seq_mono_weights_f32",
    "projected_clamp_loop_gates_f32",
    "fused_grad_scale_cos_bf16_f32",
    "fused_grad_scale_cos_f32",
)


def digest(p: Path) -> str:
    if not p.is_file() or p.is_symlink():
        raise RuntimeError(f"missing or symlinked file: {p}")
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check(folder: Path = HERE) -> dict:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        p = folder / name
        if not p.resolve().is_relative_to(folder.resolve()):
            raise RuntimeError(f"invalid path: {name}")
        got = digest(p)
        if got != expected:
            raise RuntimeError(f"digest mismatch in {name}: got {got}, expected {expected}")
        raw_txt = p.read_text(encoding="utf-8")
        for pat in SECRET_PATTERNS:
            if pat.search(raw_txt):
                raise RuntimeError(f"secret-like token pattern matched in {name}")
        if name.endswith(".py"):
            ast.parse(p.read_bytes(), filename=name)
        if name.endswith(".json"):
            json.loads(raw_txt)

    ptx = (folder / "rattle_uncollapse_sm87.ptx").read_text(encoding="utf-8")
    if ".target sm_87\n" not in ptx or ptx.count(".visible .entry ") != len(REQUIRED_SM87_KERNELS):
        raise RuntimeError(
            f"SM87 PTX kernel count mismatch (expected sm_87 with {len(REQUIRED_SM87_KERNELS)} visible entries)"
        )
    for kname in REQUIRED_SM87_KERNELS:
        if kname not in ptx:
            raise RuntimeError(f"SM87 PTX missing required kernel entry symbol: {kname}")

    antt_lines = (folder / "LoopUncollapsePolicy.antt").read_text(encoding="utf-8").splitlines()
    if any(ln.lstrip().startswith("axiom ") for ln in antt_lines):
        raise RuntimeError("unexpected axiom in LoopUncollapsePolicy.antt")
    if any("sorry" in ln.lower() for ln in antt_lines):
        raise RuntimeError("unexpected sorry/hole marker in LoopUncollapsePolicy.antt")

    proof_rec = json.loads((folder / "proof_receipt.json").read_text(encoding="utf-8"))
    if proof_rec.get("clean_rc") != 0 or proof_rec.get("mutants_rejected") != proof_rec.get("mutants_total"):
        raise RuntimeError("proof_receipt.json does not report clean pass with all mutants rejected")
    if proof_rec.get("source_sha256") != digest(folder / "LoopUncollapsePolicy.antt"):
        raise RuntimeError("proof_receipt.json source_sha256 does not match LoopUncollapsePolicy.antt")

    cert_rec = json.loads((folder / "cert_gate_receipt.json").read_text(encoding="utf-8"))
    if (
        not cert_rec.get("ok")
        or cert_rec.get("build_rc") != 0
        or cert_rec.get("check_rc") != 0
        or cert_rec.get("native_exit_code") != 42
        or cert_rec.get("mutants_rejected") != cert_rec.get("mutants_total")
        or cert_rec.get("mutants_total", 0) < 2
    ):
        raise RuntimeError("cert_gate_receipt.json failed certified ARM64 ELF verification criteria")
    if cert_rec.get("source_sha256") != digest(folder / "loop_uncollapse_lr_hotload_gate.rt"):
        raise RuntimeError("cert_gate_receipt.json source_sha256 does not match loop_uncollapse_lr_hotload_gate.rt")

    parity_rec = json.loads((folder / "sm87_parity_receipt.json").read_text(encoding="utf-8"))
    if (
        not parity_rec.get("ok")
        or parity_rec.get("kernels_verified") != 5
        or parity_rec.get("seq_mono_weights_max_err", 1.0) != 0.0
        or parity_rec.get("projected_clamp_f32_err_param", 1.0) != 0.0
        or parity_rec.get("fused_grad_scale_max_err", 1.0) != 0.0
        or not parity_rec.get("nan_inf_detection_ok")
    ):
        raise RuntimeError("sm87_parity_receipt.json failed 5-kernel parity criteria")

    return {
        "ok": True,
        "files_verified": len(manifest["files"]),
        "kernels_verified": parity_rec.get("kernels_verified"),
        "bench_speedup_x": parity_rec.get("bench_speedup_x"),
        "ptx_sha256": digest(folder / "rattle_uncollapse_sm87.ptx"),
        "antt_sha256": digest(folder / "LoopUncollapsePolicy.antt"),
        "cert_elf_sha256": cert_rec.get("elf_sha256"),
        "cubin_sha256": parity_rec.get("cubin_sha256"),
        "antt_mutants_rejected": f"{proof_rec['mutants_rejected']}/{proof_rec['mutants_total']}",
        "cert_mutants_rejected": f"{cert_rec['mutants_rejected']}/{cert_rec['mutants_total']}",
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
