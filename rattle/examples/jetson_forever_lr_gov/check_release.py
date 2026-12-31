#!/usr/bin/env python3
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the jetson_forever_lr_gov source package without requiring GPU or network."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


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
        if name.endswith(".py"):
            ast.parse(p.read_bytes(), filename=name)
    ptx = (folder / "forever_lr_gov_sm87.ptx").read_text(encoding="utf-8")
    if ".target sm_87\n" not in ptx or ptx.count(".visible .entry ") != 3:
        raise RuntimeError("SM87 PTX kernel list mismatch")
    antt_lines = (folder / "ForeverLRGovernor.antt").read_text(encoding="utf-8").splitlines()
    if any(ln.lstrip().startswith("axiom ") for ln in antt_lines):
        raise RuntimeError("unexpected axiom in ForeverLRGovernor.antt")
    return {
        "ok": True,
        "files_verified": len(manifest["files"]),
        "ptx_sha256": digest(folder / "forever_lr_gov_sm87.ptx"),
        "antt_sha256": digest(folder / "ForeverLRGovernor.antt"),
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
