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
    if ".target sm_87\n" not in ptx or ptx.count(".visible .entry ") != 2:
        raise RuntimeError("SM87 PTX kernel list mismatch (expected sm_87 with 2 visible entries)")
    if "seq_mono_weights_f32" not in ptx or "projected_clamp_loop_gates_master_bf16" not in ptx:
        raise RuntimeError("SM87 PTX missing required kernel entry symbols")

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

    parity_rec = json.loads((folder / "sm87_parity_receipt.json").read_text(encoding="utf-8"))
    if not parity_rec.get("ok") or parity_rec.get("seq_mono_weights_max_err", 1.0) != 0.0:
        raise RuntimeError("sm87_parity_receipt.json failed parity check")

    return {
        "ok": True,
        "files_verified": len(manifest["files"]),
        "ptx_sha256": digest(folder / "rattle_uncollapse_sm87.ptx"),
        "antt_sha256": digest(folder / "LoopUncollapsePolicy.antt"),
        "cubin_sha256": parity_rec.get("cubin_sha256"),
        "mutants_rejected": f"{proof_rec['mutants_rejected']}/{proof_rec['mutants_total']}",
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
