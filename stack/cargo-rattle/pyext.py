# Copyright 2026-2027 Rattle Foundation / RAF contributors
# SPDX-License-Identifier: Apache-2.0
"""Rattle Python interop (`cargo rattle pyext`): generate CPython stable ABI (`abi3`)
bindings, PEP 484 `.pyi` stubs, optional `torch.library` custom ops, and reproducible
PEP 427 wheels around Rattle libraries, with integrated formal proof attestation.

Design follows `rfcs/0000-python-interop.md`:
  - Exported Rattle `extern "C"` functions are checked from `cargo rattle contracts`
    (compiler-resolved types, `total` / `never_panics` marks, and `requires` / `ensures`
    clauses).
  - Supports both safe Rattle slice/reference exports (`&[T]`, `&mut [T]`, `&T`, `&mut T`,
    zero `unsafe` in Rattle and provable with `cargo rattle prove`) and legacy raw-pointer
    buffer pairs (`*const T, usize` / `*mut T, usize` / `*mut T`).
  - Generated CPython 3.11+ `abi3` C code enforces PEP 3118 dtype/format/contiguity/
    alignment checks, aligned non-null sentinels for empty slices, pairwise mutable-buffer
    non-overlap alias checks (`ValueError`), exact integer overflow checks (`OverflowError`),
    and IEEE-754 floating-point environment save/reset/restore (`FE_DFL_ENV`).
  - Every generated package and wheel records its exact proof status (A1 MIR/contract
    proof verdict, 0-axiom check, library SHA-256) and prints RFC hypotheses H1..H8.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import stat
import tempfile
import sys
import sysconfig
import zipfile


ABI_TAG = "cp311-abi3"
PY_LIMITED_API_HEX = "0x030B0000"

RFC_HYPOTHESES = (
    "H1: The generated CPython abi3 binding, CPython runtime, NumPy/PyTorch buffer exporter, "
    "and system C compiler/linker are trusted (level A1: Rattle code proved down to MIR/contracts).",
    "H2: The host process uses the system libc linked into CPython rather than Rattle's libc-free model.",
    "H3: A panic inside an exported Rattle function aborts the process; exports should be #[total] / #[never_panics].",
    "H4: Single-threaded buffer access is assumed during each call (no concurrent mutation from another thread / free-threaded Python).",
    "H5: Caller-supplied PEP 3118 buffers must remain valid for the duration of the Py_buffer view.",
    "H6: Output buffers are caller-allocated or scalar out-parameters; no heap allocation crosses the FFI boundary.",
    "H7: The binding saves the C floating-point environment, sets FE_DFL_ENV before entering Rattle, and restores it on return.",
    "H8: On Linux the shared library and extension link with -Wl,-z,nodelete so dlclose cannot unload Rattle runtime state.",
)

# Numeric scalar type descriptors:
# rattle_type -> (c_type, py_stub_type, kind, min_val, max_val, align, format_chars)
SCALAR_TYPES = {
    "bool": ("bool", "bool", "bool", 0, 1, 1, "?"),
    "u8": ("uint8_t", "int", "uint", 0, (1 << 8) - 1, 1, "B"),
    "u16": ("uint16_t", "int", "uint", 0, (1 << 16) - 1, 2, "H"),
    "u32": ("uint32_t", "int", "uint", 0, (1 << 32) - 1, 4, "I"),
    "u64": ("uint64_t", "int", "uint", 0, (1 << 64) - 1, 8, "Q"),
    "usize": ("size_t", "int", "uint", 0, (1 << 64) - 1, 8, "N"),
    "i8": ("int8_t", "int", "sint", -(1 << 7), (1 << 7) - 1, 1, "b"),
    "i16": ("int16_t", "int", "sint", -(1 << 15), (1 << 15) - 1, 2, "h"),
    "i32": ("int32_t", "int", "sint", -(1 << 31), (1 << 31) - 1, 4, "i"),
    "i64": ("int64_t", "int", "sint", -(1 << 63), (1 << 63) - 1, 8, "q"),
    "isize": ("ptrdiff_t", "int", "sint", -(1 << 63), (1 << 63) - 1, 8, "n"),
    "f32": ("float", "float", "float", None, None, 4, "f"),
    "f64": ("double", "float", "float", None, None, 8, "d"),
}

BUFFER_ELEM_TYPES = {
    "f32", "f64",
    "u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64", "usize", "isize",
}

TORCH_DTYPE_MAP = {
    "f32": "torch.float32",
    "f64": "torch.float64",
    "u8": "torch.uint8",
    "i8": "torch.int8",
    "i16": "torch.int16",
    "i32": "torch.int32",
    "i64": "torch.int64",
    "u16": "torch.uint16",
    "u32": "torch.uint32",
    "u64": "torch.uint64",
}

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SLICE_IMM_RE = re.compile(r"^&(?:'[A-Za-z0-9_]+\s+)?\[([A-Za-z0-9_]+)\]$")
_SLICE_MUT_RE = re.compile(r"^&(?:'[A-Za-z0-9_]+\s+)?mut\s+\[([A-Za-z0-9_]+)\]$")
_REF_IMM_RE = re.compile(r"^&(?:'[A-Za-z0-9_]+\s+)?([A-Za-z0-9_]+)$")
_REF_MUT_RE = re.compile(r"^&(?:'[A-Za-z0-9_]+\s+)?mut\s+([A-Za-z0-9_]+)$")
_PTR_CONST_RE = re.compile(r"^\*const\s+([A-Za-z0-9_]+)$")
_PTR_MUT_RE = re.compile(r"^\*mut\s+([A-Za-z0-9_]+)$")


def _norm_type(ty_obj) -> str:
    if isinstance(ty_obj, dict):
        raw = ty_obj.get("resolved") or ty_obj.get("written") or ""
    else:
        raw = str(ty_obj or "")
    s = re.sub(r"\s+", " ", raw.strip())
    # Normalize common core::ffi aliases
    s = s.replace("core::ffi::c_int", "i32").replace("c_int", "i32")
    s = s.replace("core::ffi::c_uint", "u32").replace("c_uint", "u32")
    s = s.replace("core::ffi::c_float", "f32").replace("core::ffi::c_double", "f64")
    return s


def _sanitize_c_ident(name: str) -> str:
    if not _IDENT_RE.match(name):
        raise ValueError(f"unsupported identifier for C/Python binding: {name!r}")
    return name


def _c_string_literal(text: str) -> str:
    out = []
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif 32 <= ord(ch) < 127:
            out.append(ch)
        else:
            for b in ch.encode("utf-8"):
                out.append(f"\\x{b:02x}")
    return '"' + "".join(out) + '"'


def _parse_export_from_source(source_files: list[Path]) -> list[dict]:
    """Fallback parser for `#[unsafe(no_mangle)] pub [unsafe] extern "C" fn ...` when
    --library is used without a Rattle compiler (e.g. prebuilt Bazel shared library)."""
    fn_re = re.compile(
        r"(?P<attrs>(?:#\[[^\]]+\]\s*)*)"
        r"pub\s+(?P<unsafe>unsafe\s+)?extern\s+\"C\"\s+fn\s+"
        r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*\((?P<params>[^)]*)\)"
        r"(?:\s*->\s*(?P<ret>[^{;\n]+?))?"
        r"(?P<clauses>(?:\s*(?:requires|ensures)\s*\{[^}]*\})*)\s*\{",
        re.MULTILINE | re.DOTALL,
    )
    exports = []
    for path in source_files:
        text = path.read_text(encoding="utf-8", errors="replace")
        for m in fn_re.finditer(text):
            attrs = m.group("attrs") or ""
            if "no_mangle" not in attrs and "export_name" not in attrs:
                continue
            marks = []
            if "#[total]" in attrs:
                marks.append("total")
            if "never_panics" in attrs:
                marks.append("never_panics")
            params = []
            raw_params = m.group("params").strip()
            if raw_params:
                for part in raw_params.split(","):
                    part = part.strip()
                    if not part or ":" not in part:
                        continue
                    pname, pty = part.split(":", 1)
                    params.append({
                        "name": pname.strip(),
                        "type": {"written": pty.strip(), "resolved": pty.strip()},
                    })
            ret_raw = (m.group("ret") or "()").strip()
            clauses = []
            for cm in re.finditer(r"(requires|ensures)\s*\{([^}]*)\}", m.group("clauses") or "", re.DOTALL):
                clauses.append({"kind": cm.group(1), "text": " ".join(cm.group(2).split())})
            exports.append({
                "name": m.group("name"),
                "path": m.group("name"),
                "file": str(path),
                "extern": "C",
                "exported": True,
                "unsafe": bool(m.group("unsafe")),
                "marks": marks,
                "parameters": params,
                "result": {"written": ret_raw, "resolved": ret_raw},
                "clauses": clauses,
            })
    return exports


def parse_contracts_jsonl(jsonl_text: str, crate_name: str | None = None) -> list[dict]:
    """Extract exported `extern "C"` functions from `cargo rattle contracts --message-format json`."""
    exports = []
    for line in jsonl_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("reason") != "function":
            continue
        if obj.get("extern") != "C":
            continue
        if not obj.get("exported", False):
            continue
        if obj.get("test_only", False) or obj.get("from_macro", False):
            continue
        if crate_name and obj.get("path") and not obj["path"].startswith(crate_name + "::"):
            continue
        exports.append(obj)
    return exports


def analyze_export(fn_obj: dict, *, status_return: str = "auto", strip_prefix: str = "") -> dict:
    """Convert a Rattle function metadata record into a typed Python/C binding spec."""
    c_name = _sanitize_c_ident(fn_obj["name"])
    py_name = c_name
    if strip_prefix and py_name.startswith(strip_prefix) and len(py_name) > len(strip_prefix):
        py_name = py_name[len(strip_prefix):]
    py_name = _sanitize_c_ident(py_name)

    raw_params = fn_obj.get("parameters") or []
    ret_ty = _norm_type(fn_obj.get("result") or "()")
    if ret_ty not in ("()", "") and ret_ty not in SCALAR_TYPES:
        raise ValueError(f"export `{c_name}`: unsupported return type `{ret_ty}` for Python abi3 v1")

    # Classify parameters into Python arguments, C arguments, buffers, and scalar out-params.
    py_args = []     # arguments passed by Python caller
    c_params = []    # C function declaration parameters
    out_params = []  # stack-allocated out scalars returned to Python
    buffers = []     # PEP 3118 buffers for overlap checking & release

    i = 0
    while i < len(raw_params):
        p = raw_params[i]
        pname = _sanitize_c_ident(p["name"])
        pty = _norm_type(p.get("type"))

        m_s_imm = _SLICE_IMM_RE.match(pty)
        m_s_mut = _SLICE_MUT_RE.match(pty)
        m_r_imm = _REF_IMM_RE.match(pty)
        m_r_mut = _REF_MUT_RE.match(pty)
        m_p_const = _PTR_CONST_RE.match(pty)
        m_p_mut = _PTR_MUT_RE.match(pty)

        if m_s_imm:
            elem = m_s_imm.group(1)
            if elem not in BUFFER_ELEM_TYPES:
                raise ValueError(f"export `{c_name}` param `{pname}`: unsupported slice element `{elem}`")
            spec = {
                "kind": "slice",
                "abi": "rattle_slice",
                "name": pname,
                "elem": elem,
                "writable": False,
                "buf_var": f"buf_{len(buffers)}",
            }
            py_args.append(spec)
            buffers.append(spec)
            c_params.append({"kind": "rattle_slice", "elem": elem, "writable": False, "name": pname, "arg": spec})
            i += 1
            continue

        if m_s_mut:
            elem = m_s_mut.group(1)
            if elem not in BUFFER_ELEM_TYPES:
                raise ValueError(f"export `{c_name}` param `{pname}`: unsupported mutable slice element `{elem}`")
            spec = {
                "kind": "slice",
                "abi": "rattle_slice",
                "name": pname,
                "elem": elem,
                "writable": True,
                "buf_var": f"buf_{len(buffers)}",
            }
            py_args.append(spec)
            buffers.append(spec)
            c_params.append({"kind": "rattle_slice", "elem": elem, "writable": True, "name": pname, "arg": spec})
            i += 1
            continue

        if (m_p_const or m_p_mut) and i + 1 < len(raw_params):
            next_ty = _norm_type(raw_params[i + 1].get("type"))
            if next_ty == "usize":
                elem = (m_p_const or m_p_mut).group(1)
                if elem not in BUFFER_ELEM_TYPES:
                    raise ValueError(f"export `{c_name}` param `{pname}`: unsupported pointer buffer element `{elem}`")
                writable = bool(m_p_mut)
                spec = {
                    "kind": "slice",
                    "abi": "ptr_len",
                    "name": pname,
                    "elem": elem,
                    "writable": writable,
                    "buf_var": f"buf_{len(buffers)}",
                }
                py_args.append(spec)
                buffers.append(spec)
                c_params.append({"kind": "ptr", "elem": elem, "writable": writable, "name": pname, "arg": spec})
                c_params.append({"kind": "len", "name": _sanitize_c_ident(raw_params[i + 1]["name"]), "arg": spec})
                i += 2
                continue

        if m_r_mut or m_p_mut:
            elem = (m_r_mut or m_p_mut).group(1)
            if elem not in SCALAR_TYPES:
                raise ValueError(f"export `{c_name}` param `{pname}`: unsupported out-parameter type `{elem}`")
            out_spec = {
                "kind": "out_scalar",
                "name": pname,
                "elem": elem,
                "c_var": f"out_{len(out_params)}",
            }
            out_params.append(out_spec)
            c_params.append({"kind": "out_ptr", "elem": elem, "name": pname, "out": out_spec})
            i += 1
            continue

        if m_r_imm:
            elem = m_r_imm.group(1)
            if elem not in SCALAR_TYPES:
                raise ValueError(f"export `{c_name}` param `{pname}`: unsupported ref type `{elem}`")
            spec = {"kind": "scalar_ref", "name": pname, "elem": elem, "c_var": f"arg_{len(py_args)}"}
            py_args.append(spec)
            c_params.append({"kind": "in_ptr", "elem": elem, "name": pname, "arg": spec})
            i += 1
            continue

        if pty in SCALAR_TYPES:
            spec = {"kind": "scalar", "name": pname, "elem": pty, "c_var": f"arg_{len(py_args)}"}
            py_args.append(spec)
            c_params.append({"kind": "scalar", "elem": pty, "name": pname, "arg": spec})
            i += 1
            continue

        raise ValueError(f"export `{c_name}` param `{pname}`: unsupported FFI type `{pty}` for Python abi3 v1")

    # Determine whether the C return value is a status code (0=ok, nonzero=exception) or a value.
    if status_return == "always":
        is_status = ret_ty in ("i32", "u32")
    elif status_return == "never":
        is_status = False
    else:  # auto
        is_status = (ret_ty in ("i32", "u32")) and (bool(out_params) or bool(buffers))

    clauses = fn_obj.get("clauses") or []
    requires = [c["text"] for c in clauses if c.get("kind") == "requires"]
    ensures = [c["text"] for c in clauses if c.get("kind") == "ensures"]
    marks = sorted(set(fn_obj.get("marks") or []))

    return {
        "c_name": c_name,
        "py_name": py_name,
        "ret_ty": ret_ty or "()",
        "is_status": is_status,
        "py_args": py_args,
        "c_params": c_params,
        "out_params": out_params,
        "buffers": buffers,
        "unsafe": bool(fn_obj.get("unsafe", False)),
        "marks": marks,
        "requires": requires,
        "ensures": ensures,
        "header": fn_obj.get("header") or "",
    }


def _c_return_conversion(elem: str, expr: str) -> str:
    _, _, kind, _, _, _, _ = SCALAR_TYPES[elem]
    if kind == "bool":
        return f"PyBool_FromLong((long)({expr}))"
    if kind == "uint":
        return f"PyLong_FromUnsignedLongLong((unsigned long long)({expr}))"
    if kind == "sint":
        return f"PyLong_FromLongLong((long long)({expr}))"
    return f"PyFloat_FromDouble((double)({expr}))"


def generate_c_extension(module_name: str, exports: list[dict]) -> str:
    """Generate a self-contained CPython 3.11+ stable ABI (`abi3`) C extension source."""
    ext_mod = f"_{_sanitize_c_ident(module_name)}"

    # Collect required Rattle slice structs
    slice_typedefs = []
    seen_slices = set()
    for ex in exports:
        for cp in ex["c_params"]:
            if cp["kind"] == "rattle_slice":
                key = (cp["elem"], cp["writable"])
                if key not in seen_slices:
                    seen_slices.add(key)
                    c_ty = SCALAR_TYPES[cp["elem"]][0]
                    qual = "" if cp["writable"] else "const "
                    sname = f"rattle_slice_{'mut' if cp['writable'] else 'const'}_{cp['elem']}"
                    slice_typedefs.append(
                        f"typedef struct {{ {qual}{c_ty} *ptr; size_t len; }} {sname};"
                    )

    # Extern declarations for Rattle shared library symbols
    extern_decls = []
    for ex in exports:
        c_ret = "void" if ex["ret_ty"] in ("()", "") else SCALAR_TYPES[ex["ret_ty"]][0]
        plist = []
        for cp in ex["c_params"]:
            if cp["kind"] == "rattle_slice":
                sname = f"rattle_slice_{'mut' if cp['writable'] else 'const'}_{cp['elem']}"
                plist.append(f"{sname} {cp['name']}")
            elif cp["kind"] == "ptr":
                c_ty = SCALAR_TYPES[cp["elem"]][0]
                qual = "" if cp["writable"] else "const "
                plist.append(f"{qual}{c_ty} *{cp['name']}")
            elif cp["kind"] == "len":
                plist.append(f"size_t {cp['name']}")
            elif cp["kind"] == "out_ptr":
                c_ty = SCALAR_TYPES[cp["elem"]][0]
                plist.append(f"{c_ty} *{cp['name']}")
            elif cp["kind"] == "in_ptr":
                c_ty = SCALAR_TYPES[cp["elem"]][0]
                plist.append(f"const {c_ty} *{cp['name']}")
            else:
                c_ty = SCALAR_TYPES[cp["elem"]][0]
                plist.append(f"{c_ty} {cp['name']}")
        params_str = ", ".join(plist) if plist else "void"
        extern_decls.append(f"extern {c_ret} {ex['c_name']}({params_str});")

    lines = [
        "/* SPDX-License-Identifier: Apache-2.0 */",
        "/* Auto-generated by `cargo rattle pyext` (CPython 3.11+ stable ABI, RFC 0000-python-interop). */",
        f"#define Py_LIMITED_API {PY_LIMITED_API_HEX}",
        "#define PY_SSIZE_T_CLEAN",
        "#include <Python.h>",
        "#include <fenv.h>",
        "#include <limits.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <string.h>",
        "",
        "/* Aligned non-null sentinel for zero-length slices so Rattle &[T]/&mut [T] never sees NULL. */",
        "#if defined(__GNUC__) || defined(__clang__)",
        "#define RATTLE_UNUSED __attribute__((unused))",
        "#else",
        "#define RATTLE_UNUSED",
        "#endif",
        "RATTLE_UNUSED static uint64_t rattle_empty_sentinel[2] = {0, 0};",
        "",
        "RATTLE_UNUSED static int rattle_is_little_endian(void) {",
        "    uint16_t v = 1;",
        "    return *((const unsigned char *)&v) == 1;",
        "}",
        "",
        "RATTLE_UNUSED static int rattle_format_matches(const char *fmt, char expected_code, size_t itemsize, int allow_null_u8) {",
        "    if (fmt == NULL) {",
        "        return allow_null_u8 && itemsize == 1;",
        "    }",
        "    char prefix = '@';",
        "    const char *code_ptr = fmt;",
        "    if (fmt[0] == '@' || fmt[0] == '=' || fmt[0] == '<' || fmt[0] == '>' || fmt[0] == '!') {",
        "        prefix = fmt[0];",
        "        code_ptr = fmt + 1;",
        "    }",
        "    if (code_ptr[0] == '\\0' || code_ptr[1] != '\\0') {",
        "        return 0;",
        "    }",
        "    if (itemsize > 1) {",
        "        int le = rattle_is_little_endian();",
        "        if (prefix == '<' && !le) return 0;",
        "        if ((prefix == '>' || prefix == '!') && le) return 0;",
        "    }",
        "    char c = code_ptr[0];",
        "    if (c == expected_code) {",
        "        return 1;",
        "    }",
        "    /* On LP64 Linux, NumPy exports uint64/int64 as 'L'/'l' or 'Q'/'q'; on LLP64/ILP32, uint32/int32 as 'L'/'l' or 'I'/'i'. */",
        "    if (expected_code == 'Q' && c == 'L' && sizeof(unsigned long) == 8) return 1;",
        "    if (expected_code == 'q' && c == 'l' && sizeof(long) == 8) return 1;",
        "    if (expected_code == 'I' && c == 'L' && sizeof(unsigned long) == 4) return 1;",
        "    if (expected_code == 'i' && c == 'l' && sizeof(long) == 4) return 1;",
        "    if (expected_code == 'N') {",
        "        if (sizeof(size_t) == 8 && (c == 'Q' || (c == 'L' && sizeof(unsigned long) == 8))) return 1;",
        "        if (sizeof(size_t) == 4 && (c == 'I' || (c == 'L' && sizeof(unsigned long) == 4))) return 1;",
        "    }",
        "    if (expected_code == 'n') {",
        "        if (sizeof(ptrdiff_t) == 8 && (c == 'q' || (c == 'l' && sizeof(long) == 8))) return 1;",
        "        if (sizeof(ptrdiff_t) == 4 && (c == 'i' || (c == 'l' && sizeof(long) == 4))) return 1;",
        "    }",
        "    return 0;",
        "}",
        "",
        "RATTLE_UNUSED static int rattle_acquire_buffer(",
        "    PyObject *obj, Py_buffer *view, int writable,",
        "    size_t elem_size, size_t elem_align, char fmt_code, const char *type_name",
        ") {",
        "    int flags = PyBUF_ND | PyBUF_FORMAT | PyBUF_C_CONTIGUOUS;",
        "    if (writable) {",
        "        flags |= PyBUF_WRITABLE;",
        "    }",
        "    if (PyObject_GetBuffer(obj, view, flags) != 0) {",
        "        if (PyErr_ExceptionMatches(PyExc_BufferError)) {",
        "            PyErr_Clear();",
        "            PyErr_Format(PyExc_ValueError, \"buffer for %s must be C-contiguous%s\",",
        "                         type_name, writable ? \" and writable\" : \"\");",
        "        }",
        "        return -1;",
        "    }",
        "    if ((size_t)view->itemsize != elem_size ||",
        "        !rattle_format_matches(view->format, fmt_code, elem_size, fmt_code == 'B')) {",
        "        PyErr_Format(PyExc_TypeError, \"expected native %s buffer (itemsize=%zu), got format=%s itemsize=%zd\",",
        "                     type_name, elem_size, view->format ? view->format : \"<null>\", view->itemsize);",
        "        PyBuffer_Release(view);",
        "        return -1;",
        "    }",
        "    if (view->len < 0 || ((size_t)view->len % elem_size) != 0) {",
        "        PyErr_SetString(PyExc_ValueError, \"buffer byte length is not a multiple of element size\");",
        "        PyBuffer_Release(view);",
        "        return -1;",
        "    }",
        "    if (view->len > 0 && (((uintptr_t)view->buf) % elem_align) != 0) {",
        "        PyErr_Format(PyExc_ValueError, \"buffer pointer is not %zu-byte aligned for %s\", elem_align, type_name);",
        "        PyBuffer_Release(view);",
        "        return -1;",
        "    }",
        "    return 0;",
        "}",
        "",
        "RATTLE_UNUSED static int rattle_buffers_overlap(const Py_buffer *a, const Py_buffer *b) {",
        "    if (a->len <= 0 || b->len <= 0) {",
        "        return 0;",
        "    }",
        "    uintptr_t a0 = (uintptr_t)a->buf;",
        "    uintptr_t alen = (uintptr_t)a->len;",
        "    uintptr_t b0 = (uintptr_t)b->buf;",
        "    uintptr_t blen = (uintptr_t)b->len;",
        "    if (a0 > UINTPTR_MAX - alen || b0 > UINTPTR_MAX - blen) {",
        "        return 1;",
        "    }",
        "    uintptr_t a1 = a0 + alen;",
        "    uintptr_t b1 = b0 + blen;",
        "    return (a0 < b1) && (b0 < a1);",
        "}",
        "",
        "RATTLE_UNUSED static int rattle_parse_uint(PyObject *obj, unsigned long long max_val, unsigned long long *out, const char *type_name) {",
        "    if (PyBool_Check(obj) || !PyLong_Check(obj)) {",
        "        PyErr_Format(PyExc_TypeError, \"expected int for %s\", type_name);",
        "        return -1;",
        "    }",
        "    int overflow = 0;",
        "    long long signed_v = PyLong_AsLongLongAndOverflow(obj, &overflow);",
        "    if (overflow < 0 || (overflow == 0 && signed_v < 0)) {",
        "        PyErr_Format(PyExc_OverflowError, \"negative value out of range for %s\", type_name);",
        "        return -1;",
        "    }",
        "    unsigned long long v = PyLong_AsUnsignedLongLong(obj);",
        "    if (v == (unsigned long long)-1 && PyErr_Occurred()) {",
        "        return -1;",
        "    }",
        "    if (v > max_val) {",
        "        PyErr_Format(PyExc_OverflowError, \"value out of range for %s\", type_name);",
        "        return -1;",
        "    }",
        "    *out = v;",
        "    return 0;",
        "}",
        "",
        "RATTLE_UNUSED static int rattle_parse_sint(PyObject *obj, long long min_val, long long max_val, long long *out, const char *type_name) {",
        "    if (PyBool_Check(obj) || !PyLong_Check(obj)) {",
        "        PyErr_Format(PyExc_TypeError, \"expected int for %s\", type_name);",
        "        return -1;",
        "    }",
        "    int overflow = 0;",
        "    long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);",
        "    if (v == -1 && PyErr_Occurred()) {",
        "        return -1;",
        "    }",
        "    if (overflow != 0 || v < min_val || v > max_val) {",
        "        PyErr_Format(PyExc_OverflowError, \"value out of range for %s\", type_name);",
        "        return -1;",
        "    }",
        "    *out = v;",
        "    return 0;",
        "}",
        "",
    ]

    if slice_typedefs:
        lines.extend(slice_typedefs)
        lines.append("")
    lines.extend(extern_decls)
    lines.append("")

    # Wrapper functions
    for ex in exports:
        py_name = ex["py_name"]
        c_name = ex["c_name"]
        n_py = len(ex["py_args"])
        args_param = "PyObject *const *Py_UNUSED(args)" if n_py == 0 else "PyObject *const *args"
        lines.append(f"static PyObject *py_{py_name}(PyObject *Py_UNUSED(self), {args_param}, Py_ssize_t nargs) {{")
        lines.append(f"    if (nargs != {n_py}) {{")
        lines.append(f"        PyErr_Format(PyExc_TypeError, \"{py_name}() takes exactly {n_py} argument(s) (%zd given)\", nargs);")
        lines.append("        return NULL;")
        lines.append("    }")

        # Declare buffer views + acquisition flags
        for b in ex["buffers"]:
            lines.append(f"    Py_buffer {b['buf_var']};")
            lines.append(f"    int has_{b['buf_var']} = 0;")
        # Declare scalar locals
        for arg in ex["py_args"]:
            if arg["kind"] in ("scalar", "scalar_ref"):
                c_ty = SCALAR_TYPES[arg["elem"]][0]
                lines.append(f"    {c_ty} {arg['c_var']} = 0;")
        # Declare out-parameter locals
        for op in ex["out_params"]:
            c_ty = SCALAR_TYPES[op["elem"]][0]
            lines.append(f"    {c_ty} {op['c_var']} = 0;")
        lines.append("    PyObject *ret_obj = NULL;")

        # Parse arguments
        for idx, arg in enumerate(ex["py_args"]):
            if arg["kind"] == "slice":
                elem = arg["elem"]
                c_ty, _, _, _, _, align, fmt_code = SCALAR_TYPES[elem]
                wr = 1 if arg["writable"] else 0
                lines.append(
                    f"    if (rattle_acquire_buffer(args[{idx}], &{arg['buf_var']}, {wr}, "
                    f"sizeof({c_ty}), {align}, '{fmt_code}', \"{elem}\") != 0) {{ goto cleanup; }}"
                )
                lines.append(f"    has_{arg['buf_var']} = 1;")
            else:
                elem = arg["elem"]
                c_ty, _, kind, min_v, max_v, _, _ = SCALAR_TYPES[elem]
                if kind == "bool":
                    lines.append(f"    if (!PyBool_Check(args[{idx}])) {{")
                    lines.append(f"        PyErr_SetString(PyExc_TypeError, \"expected bool for argument '{arg['name']}'\");")
                    lines.append("        goto cleanup;")
                    lines.append("    }")
                    lines.append(f"    {arg['c_var']} = (args[{idx}] == Py_True);")
                elif kind == "uint":
                    max_lit = "ULLONG_MAX" if max_v == (1 << 64) - 1 else f"{max_v}ULL"
                    lines.append("    {")
                    lines.append("        unsigned long long tmp_u = 0;")
                    lines.append(f"        if (rattle_parse_uint(args[{idx}], {max_lit}, &tmp_u, \"{elem}\") != 0) {{ goto cleanup; }}")
                    lines.append(f"        {arg['c_var']} = ({c_ty})tmp_u;")
                    lines.append("    }")
                elif kind == "sint":
                    min_lit = "LLONG_MIN" if min_v == -(1 << 63) else f"{min_v}LL"
                    max_lit = "LLONG_MAX" if max_v == (1 << 63) - 1 else f"{max_v}LL"
                    lines.append("    {")
                    lines.append("        long long tmp_s = 0;")
                    lines.append(f"        if (rattle_parse_sint(args[{idx}], {min_lit}, {max_lit}, &tmp_s, \"{elem}\") != 0) {{ goto cleanup; }}")
                    lines.append(f"        {arg['c_var']} = ({c_ty})tmp_s;")
                    lines.append("    }")
                else:
                    lines.append("    {")
                    lines.append(f"        double tmp_f = PyFloat_AsDouble(args[{idx}]);")
                    lines.append("        if (tmp_f == -1.0 && PyErr_Occurred()) { goto cleanup; }")
                    lines.append(f"        {arg['c_var']} = ({c_ty})tmp_f;")
                    lines.append("    }")

        # Pairwise aliasing checks for every writable buffer against every other buffer
        for bi, b in enumerate(ex["buffers"]):
            if not b["writable"]:
                continue
            for bj, other in enumerate(ex["buffers"]):
                if bi == bj:
                    continue
                if other["writable"] and bj < bi:
                    continue  # already checked symmetrically
                lines.append(f"    if (rattle_buffers_overlap(&{b['buf_var']}, &{other['buf_var']})) {{")
                lines.append(
                    f"        PyErr_SetString(PyExc_ValueError, \"aliased buffers: mutable '{b['name']}' overlaps '{other['name']}'\");"
                )
                lines.append("        goto cleanup;")
                lines.append("    }")

        # Build slice structs / call arguments
        call_args = []
        for ci, cp in enumerate(ex["c_params"]):
            if cp["kind"] == "rattle_slice":
                arg = cp["arg"]
                c_ty = SCALAR_TYPES[cp["elem"]][0]
                qual = "" if cp["writable"] else "const "
                sname = f"rattle_slice_{'mut' if cp['writable'] else 'const'}_{cp['elem']}"
                sv = f"sl_{ci}"
                lines.append(f"    size_t len_{ci} = (size_t){arg['buf_var']}.len / sizeof({c_ty});")
                lines.append(
                    f"    {sname} {sv} = {{ len_{ci} == 0 ? ({qual}{c_ty} *)rattle_empty_sentinel : "
                    f"({qual}{c_ty} *){arg['buf_var']}.buf, len_{ci} }};"
                )
                call_args.append(sv)
            elif cp["kind"] == "ptr":
                arg = cp["arg"]
                c_ty = SCALAR_TYPES[cp["elem"]][0]
                qual = "" if cp["writable"] else "const "
                call_args.append(
                    f"({arg['buf_var']}.len == 0 ? ({qual}{c_ty} *)rattle_empty_sentinel : ({qual}{c_ty} *){arg['buf_var']}.buf)"
                )
            elif cp["kind"] == "len":
                arg = cp["arg"]
                c_ty = SCALAR_TYPES[arg["elem"]][0]
                call_args.append(f"((size_t){arg['buf_var']}.len / sizeof({c_ty}))")
            elif cp["kind"] == "out_ptr":
                call_args.append(f"&{cp['out']['c_var']}")
            elif cp["kind"] == "in_ptr":
                call_args.append(f"&{cp['arg']['c_var']}")
            else:
                call_args.append(cp["arg"]["c_var"])

        # Save/reset/restore floating-point environment around Rattle call (RFC H7)
        lines.append("    fenv_t saved_fenv;")
        lines.append("    int got_fenv = (fegetenv(&saved_fenv) == 0);")
        lines.append("    if (got_fenv) { fesetenv(FE_DFL_ENV); }")
        call_expr = f"{c_name}({', '.join(call_args)})"
        if ex["ret_ty"] in ("()", ""):
            lines.append(f"    {call_expr};")
        else:
            c_ret = SCALAR_TYPES[ex["ret_ty"]][0]
            lines.append(f"    {c_ret} call_res = {call_expr};")
        lines.append("    if (got_fenv) { fesetenv(&saved_fenv); }")

        # Handle return value & status mapping
        if ex["is_status"]:
            lines.append("    if (call_res == 1) {")
            lines.append(f"        PyErr_SetString(PyExc_ValueError, \"{py_name}: rejected input (status 1: length mismatch or invalid arguments)\");")
            lines.append("        goto cleanup;")
            lines.append("    }")
            lines.append("    if (call_res == 2) {")
            lines.append(f"        PyErr_SetString(PyExc_ValueError, \"{py_name}: rejected input (status 2: invalid bounds or null pointer)\");")
            lines.append("        goto cleanup;")
            lines.append("    }")
            lines.append("    if (call_res != 0) {")
            lines.append(f"        PyErr_Format(PyExc_RuntimeError, \"{py_name}: failed with status code %lld\", (long long)call_res);")
            lines.append("        goto cleanup;")
            lines.append("    }")
            if not ex["out_params"]:
                lines.append("    Py_INCREF(Py_None);")
                lines.append("    ret_obj = Py_None;")
            elif len(ex["out_params"]) == 1:
                op = ex["out_params"][0]
                lines.append(f"    ret_obj = {_c_return_conversion(op['elem'], op['c_var'])};")
            else:
                lines.append(f"    ret_obj = PyTuple_New({len(ex['out_params'])});")
                lines.append("    if (ret_obj == NULL) { goto cleanup; }")
                for oi, op in enumerate(ex["out_params"]):
                    lines.append(f"    PyObject *item_{oi} = {_c_return_conversion(op['elem'], op['c_var'])};")
                    lines.append(f"    if (item_{oi} == NULL) {{ Py_DECREF(ret_obj); ret_obj = NULL; goto cleanup; }}")
                    lines.append(f"    PyTuple_SetItem(ret_obj, {oi}, item_{oi});")
        else:
            if ex["ret_ty"] in ("()", "") and not ex["out_params"]:
                lines.append("    Py_INCREF(Py_None);")
                lines.append("    ret_obj = Py_None;")
            elif ex["ret_ty"] in ("()", "") and len(ex["out_params"]) == 1:
                op = ex["out_params"][0]
                lines.append(f"    ret_obj = {_c_return_conversion(op['elem'], op['c_var'])};")
            elif not ex["out_params"]:
                lines.append(f"    ret_obj = {_c_return_conversion(ex['ret_ty'], 'call_res')};")
            else:
                # Return (call_res, out_0, ...)
                total = (0 if ex["ret_ty"] in ("()", "") else 1) + len(ex["out_params"])
                lines.append(f"    ret_obj = PyTuple_New({total});")
                lines.append("    if (ret_obj == NULL) { goto cleanup; }")
                slot = 0
                if ex["ret_ty"] not in ("()", ""):
                    lines.append(f"    PyObject *item_r = {_c_return_conversion(ex['ret_ty'], 'call_res')};")
                    lines.append("    if (item_r == NULL) { Py_DECREF(ret_obj); ret_obj = NULL; goto cleanup; }")
                    lines.append("    PyTuple_SetItem(ret_obj, 0, item_r);")
                    slot = 1
                for oi, op in enumerate(ex["out_params"]):
                    lines.append(f"    PyObject *item_{oi} = {_c_return_conversion(op['elem'], op['c_var'])};")
                    lines.append(f"    if (item_{oi} == NULL) {{ Py_DECREF(ret_obj); ret_obj = NULL; goto cleanup; }}")
                    lines.append(f"    PyTuple_SetItem(ret_obj, {slot + oi}, item_{oi});")

        lines.append("cleanup:")
        for b in reversed(ex["buffers"]):
            lines.append(f"    if (has_{b['buf_var']}) {{ PyBuffer_Release(&{b['buf_var']}); }}")
        lines.append("    return ret_obj;")
        lines.append("}")
        lines.append("")

    # Method table & module init
    lines.append(f"static PyMethodDef {ext_mod}_methods[] = {{")
    for ex in exports:
        doc_parts = [f"Rattle export `{ex['c_name']}`."]
        if ex["marks"]:
            doc_parts.append("Marks: " + ", ".join(f"#[{m}]" for m in ex["marks"]) + ".")
        for req in ex["requires"]:
            doc_parts.append(f"requires {{ {req} }}")
        for ens in ex["ensures"]:
            doc_parts.append(f"ensures {{ {ens} }}")
        doc_lit = _c_string_literal(" ".join(doc_parts))
        lines.append(
            f"    {{\"{ex['py_name']}\", (PyCFunction)(void (*)(void))py_{ex['py_name']}, METH_FASTCALL, {doc_lit}}},"
        )
    lines.append("    {NULL, NULL, 0, NULL},")
    lines.append("};")
    lines.append("")
    lines.append(f"static struct PyModuleDef {ext_mod}_module = {{")
    lines.append("    PyModuleDef_HEAD_INIT,")
    lines.append(f"    \"{ext_mod}\",")
    lines.append(f"    \"CPython abi3 binding generated by cargo rattle pyext for {module_name}.\",")
    lines.append("    -1,")
    lines.append(f"    {ext_mod}_methods,")
    lines.append("    NULL, NULL, NULL, NULL,")
    lines.append("};")
    lines.append("")
    lines.append(f"PyMODINIT_FUNC PyInit_{ext_mod}(void) {{")
    lines.append(f"    return PyModule_Create(&{ext_mod}_module);")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def generate_py_init(module_name: str, exports: list[dict], proof_meta: dict, *, torch_ops: bool = False) -> str:
    ext_mod = f"_{_sanitize_c_ident(module_name)}"
    fn_names = [ex["py_name"] for ex in exports]
    exports_list = ", ".join(repr(n) for n in fn_names + ["RATTLE_HYPOTHESES", "__rattle_proof__", "hypotheses", "proof_summary"])
    if torch_ops:
        exports_list += ", 'register_torch_ops'"

    meta_json = json.dumps(proof_meta, indent=2, sort_keys=True)
    lines = [
        "# SPDX-License-Identifier: Apache-2.0",
        f'"""CPython abi3 Python bindings generated by `cargo rattle pyext` for `{module_name}`."""',
        "",
        "from __future__ import annotations",
        "import json as _json",
        "import os as _os",
        "import sys as _sys",
        "",
        "_dll_handle = None",
        "if _sys.platform == 'win32':",
        "    _dll_handle = _os.add_dll_directory(_os.path.dirname(_os.path.abspath(__file__)))",
        "",
        f"from . import {ext_mod} as _ext",
        "",
        "RATTLE_HYPOTHESES: tuple[str, ...] = (",
    ]
    for h in RFC_HYPOTHESES:
        lines.append(f"    {h!r},")
    lines.extend([
        ")",
        "",
        f"__rattle_proof__: dict = _json.loads({meta_json!r})",
        "",
        "",
        "def hypotheses() -> tuple[str, ...]:",
        '    """Return RFC 0000-python-interop hypotheses H1..H8 that apply at the Python boundary."""',
        "    return RATTLE_HYPOTHESES",
        "",
        "",
        "def proof_summary() -> str:",
        '    """Return a concise human-readable proof attestation for this Rattle Python module."""',
        "    p = __rattle_proof__",
        "    verdict = 'PROVED' if p.get('proved') else 'UNPROVED'",
        "    axioms = p.get('axioms', [])",
        "    return (",
        "        f\"{p.get('module')} ({p.get('version')}): {verdict} [{p.get('proof_level')}] \"",
        "        f\"exports={len(p.get('functions', []))} axioms={len(axioms)} \"",
        "        f\"target={p.get('target')} lib_sha256={str(p.get('library_sha256', ''))[:16]}\"",
        "    )",
        "",
    ])
    for n in fn_names:
        lines.append(f"{n} = _ext.{n}")
    if torch_ops:
        lines.append("from ._torch_ops import register_torch_ops")
    lines.append("")
    lines.append(f"__all__ = [{exports_list}]")
    lines.append("")
    return "\n".join(lines)


def generate_pyi_stub(module_name: str, exports: list[dict], *, torch_ops: bool = False) -> str:
    lines = [
        "# SPDX-License-Identifier: Apache-2.0",
        f"# Auto-generated PEP 484 stubs by `cargo rattle pyext` for `{module_name}`.",
        "from __future__ import annotations",
        "from typing import Any",
        "",
        "RATTLE_HYPOTHESES: tuple[str, ...]",
        "__rattle_proof__: dict[str, Any]",
        "def hypotheses() -> tuple[str, ...]: ...",
        "def proof_summary() -> str: ...",
    ]
    if torch_ops:
        lines.append("def register_torch_ops(namespace: str | None = None) -> list[str]: ...")
    lines.append("")

    for ex in exports:
        params = []
        for arg in ex["py_args"]:
            if arg["kind"] == "slice":
                params.append(f"{arg['name']}: Any")
            else:
                py_t = SCALAR_TYPES[arg["elem"]][1]
                params.append(f"{arg['name']}: {py_t}")
        if ex["is_status"]:
            if not ex["out_params"]:
                ret = "None"
            elif len(ex["out_params"]) == 1:
                ret = SCALAR_TYPES[ex["out_params"][0]["elem"]][1]
            else:
                ret = "tuple[" + ", ".join(SCALAR_TYPES[o["elem"]][1] for o in ex["out_params"]) + "]"
        else:
            if ex["ret_ty"] in ("()", "") and not ex["out_params"]:
                ret = "None"
            elif ex["ret_ty"] in ("()", "") and len(ex["out_params"]) == 1:
                ret = SCALAR_TYPES[ex["out_params"][0]["elem"]][1]
            elif not ex["out_params"]:
                ret = SCALAR_TYPES[ex["ret_ty"]][1]
            else:
                parts = ([] if ex["ret_ty"] in ("()", "") else [SCALAR_TYPES[ex["ret_ty"]][1]]) + [
                    SCALAR_TYPES[o["elem"]][1] for o in ex["out_params"]
                ]
                ret = "tuple[" + ", ".join(parts) + "]"
        lines.append(f"def {ex['py_name']}({', '.join(params)}) -> {ret}: ...")
    lines.append("")
    return "\n".join(lines)


def generate_torch_ops(module_name: str, exports: list[dict]) -> str:
    """Generate a `torch.library.custom_op` + `register_fake` adapter for slice-buffer exports."""
    mod = _sanitize_c_ident(module_name)
    lines = [
        "# SPDX-License-Identifier: Apache-2.0",
        f'"""PyTorch `torch.library.custom_op` bridge generated by `cargo rattle pyext --torch-ops` for `{mod}`."""',
        "",
        "from . import _ext",
        "",
        "_REGISTERED: dict[str, list[str]] = {}",
        "",
        "",
        "def _check_cpu_contig_numpy(t, expected_dtype, writable: bool = False):",
        "    import torch",
        "    if not isinstance(t, torch.Tensor):",
        "        raise TypeError(f'expected torch.Tensor, got {type(t).__name__}')",
        "    if t.device.type != 'cpu':",
        "        raise ValueError(f'Rattle CPU op requires CPU tensor, got {t.device}')",
        "    if t.dtype != expected_dtype:",
        "        raise TypeError(f'expected dtype {expected_dtype}, got {t.dtype}')",
        "    if writable and not t.is_contiguous():",
        "        raise ValueError('mutable output tensor must be contiguous')",
        "    t2 = t if t.is_contiguous() else t.contiguous()",
        "    return t2.detach().numpy()",
        "",
        "",
        f"def register_torch_ops(namespace: str | None = None) -> list[str]:",
        f'    """Register Rattle slice exports under `torch.ops.<namespace>.*` with fake/meta kernels."""',
        "    import torch",
        f"    ns = namespace or {mod!r}",
        "    if ns in _REGISTERED:",
        "        return list(_REGISTERED[ns])",
        "    registered: list[str] = []",
    ]

    for ex in exports:
        if not ex["buffers"]:
            continue
        # Only generate custom_ops when every buffer dtype maps cleanly to PyTorch
        if any(b["elem"] not in TORCH_DTYPE_MAP for b in ex["buffers"]):
            continue
        # Functionalize: if there is exactly 1 writable buffer (`out`/`dst`) and >=1 read-only buffers
        # with no extra out scalars, provide an out-of-place functional torch op returning a new Tensor!
        w_bufs = [b for b in ex["buffers"] if b["writable"]]
        r_bufs = [b for b in ex["buffers"] if not b["writable"]]
        if len(w_bufs) == 1 and len(r_bufs) >= 1 and not ex["out_params"] and ex["is_status"]:
            wb = w_bufs[0]
            rb0 = r_bufs[0]
            fn_name = ex["py_name"]
            py_params = []
            call_exprs = []
            for arg in ex["py_args"]:
                if arg is wb:
                    call_exprs.append("_out_np")
                elif arg["kind"] == "slice":
                    py_params.append(f"{arg['name']}: torch.Tensor")
                    call_exprs.append(f"_check_cpu_contig_numpy({arg['name']}, {TORCH_DTYPE_MAP[arg['elem']]}, False)")
                else:
                    pt = SCALAR_TYPES[arg["elem"]][1]
                    py_params.append(f"{arg['name']}: {pt}")
                    call_exprs.append(arg["name"])
            sig = ", ".join(py_params)
            wb_dtype = TORCH_DTYPE_MAP[wb["elem"]]
            lines.extend([
                f"    @torch.library.custom_op(f'{{ns}}::{fn_name}', mutates_args=())",
                f"    def _op_{fn_name}({sig}) -> torch.Tensor:",
                f"        _out = torch.empty({rb0['name']}.shape, dtype={wb_dtype}, device='cpu')",
                f"        _out_np = _out.numpy()",
                f"        _ext.{fn_name}({', '.join(call_exprs)})",
                f"        return _out",
                "",
                f"    @_op_{fn_name}.register_fake",
                f"    def _fake_{fn_name}({sig}) -> torch.Tensor:",
                f"        return torch.empty_like({rb0['name']}, dtype={wb_dtype})",
                "",
                f"    registered.append(f'{{ns}}::{fn_name}')",
            ])

    lines.extend([
        "    _REGISTERED[ns] = registered",
        "    return list(registered)",
        "",
    ])
    return "\n".join(lines)


def _zip_date_time() -> tuple[int, int, int, int, int, int]:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch is not None:
        ts = datetime.datetime.fromtimestamp(int(epoch), tz=datetime.timezone.utc)
        return (ts.year, ts.month, ts.day, ts.hour, ts.minute, ts.second)
    return (2026, 1, 1, 0, 0, 0)


def _write_reproducible_entry(zf: zipfile.ZipFile, arcname: str, payload: bytes) -> None:
    info = zipfile.ZipInfo(filename=arcname, date_time=_zip_date_time())
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    zf.writestr(info, payload)


def _record_line(arcname: str, payload: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={digest},{len(payload)}\n"


def _platform_tag() -> str:
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


def _ext_suffix() -> str:
    if sys.platform == "win32":
        return ".pyd"
    return ".abi3.so"


def compile_abi3_extension(
    cc: str,
    c_source: Path,
    lib_path: Path,
    out_so: Path,
    include_dir: str | None = None,
) -> None:
    """Compile generated CPython abi3 C source and link against the Rattle shared library."""
    inc = include_dir or sysconfig.get_path("include")
    if not inc or not (Path(inc) / "Python.h").is_file():
        raise RuntimeError(
            f"Python.h not found in {inc!r}; install python3-dev (Debian/Ubuntu: `apt install python3-dev`)"
        )
    out_so.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(cc),
        "-shared",
        "-fPIC",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{inc}",
        str(c_source),
        f"-L{lib_path.parent}",
        f"-l:{lib_path.name}",
        "-Wl,-rpath,$ORIGIN",
        "-Wl,-z,nodelete",
        "-lm",
        "-o",
        str(out_so),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"C compiler failed building abi3 extension ({' '.join(cmd)}):\n{res.stdout}\n{res.stderr}"
        )


def _plain_directory(path: Path) -> tuple[int, int]:
    """Check each component without resolving symlinks or Windows reparse points."""
    path = Path(path).absolute()
    if ".." in path.parts:
        raise ValueError(f"unsafe output directory: {path}")
    for part in reversed((path, *path.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            part.mkdir()
            info = part.lstat()
        if (not stat.S_ISDIR(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
            raise ValueError(f"output path is not a plain directory: {part}")
    return info.st_dev, info.st_ino


def _plain_output_file(path: Path) -> str | None:
    """Return a SHA-256 only for a regular, unlinked destination."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
        raise ValueError(f"output is not a plain file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    with os.fdopen(fd, "rb") as stream:
        after = os.fstat(stream.fileno())
        if (after.st_dev, after.st_ino) != (info.st_dev, info.st_ino) or not stat.S_ISREG(after.st_mode):
            raise ValueError(f"output changed while opening: {path}")
        return hashlib.file_digest(stream, "sha256").hexdigest()


class OutputPackage:
    """Stage a package privately; replace only previously generated, unmodified files.

    The inventory is a local ownership receipt, not a proof attestation. Unexpected
    files are neither removed nor included in a new wheel. A failed build publishes
    nothing; an in-process publication failure restores already-replaced files.
    """
    INVENTORY = "rattle_pyext_inventory.json"

    def __init__(self, root, module, crate, version, emit_only):
        self.root = Path(root).absolute()
        self.module, self.crate = module, crate
        self.version, self.emit_only = version, emit_only
        self.pkg = self.root / module
        self.receipt = self.root / self.INVENTORY
        self.old = {}
        self.stage = None
        self.keep_stage = False

    def _allowed(self, rel):
        direct = {f"_{self.module}.c", "rattle_proof.json",
                  f"{self.module}/__init__.py", f"{self.module}/__init__.pyi",
                  f"{self.module}/_torch_ops.py", f"{self.module}/lib{self.crate}.so",
                  f"{self.module}/_{self.module}{_ext_suffix()}"}
        if rel in direct:
            return True
        return re.fullmatch(re.escape(self.module) + r"-[A-Za-z0-9_.+!-]+-"
                            + re.escape(ABI_TAG) + r"-[A-Za-z0-9_]+\.whl", rel) is not None

    def _check_dirs(self):
        if _plain_directory(self.root) != self.root_id or _plain_directory(self.pkg) != self.pkg_id:
            raise ValueError("output directory changed during generation")

    def __enter__(self):
        self.root_id = _plain_directory(self.root)
        self.pkg_id = _plain_directory(self.pkg)
        self.receipt_hash = _plain_output_file(self.receipt)
        if self.receipt_hash is not None:
            data = json.loads(self.receipt.read_text(encoding="utf-8"))
            if (not isinstance(data, dict) or data.get("schema") != 1
                    or data.get("module") != self.module or data.get("crate") != self.crate
                    or not isinstance(data.get("files"), dict)):
                raise ValueError("output inventory is invalid or belongs to another package; choose a new output directory")
            self.old = data["files"]
            for rel, digest in self.old.items():
                if (not self._allowed(rel) or not isinstance(digest, str)
                        or not re.fullmatch(r"[0-9a-f]{64}", digest)):
                    raise ValueError("invalid generated output inventory")
                if _plain_output_file(self.root / rel) != digest:
                    raise ValueError(f"previous generated output changed: {rel}; choose a new output directory")
        if self.emit_only:
            for rel in (f"{self.module}/lib{self.crate}.so", f"{self.module}/_{self.module}{_ext_suffix()}"):
                if _plain_output_file(self.root / rel) is not None:
                    raise ValueError("emit-only needs a separate output directory from an existing native package")
        self.stage = Path(tempfile.mkdtemp(prefix=".rattle-pyext-", dir=self.root))
        (self.stage / self.module).mkdir()
        return self

    def __exit__(self, *exc):
        # Only this freshly created private staging tree is removed. Incomplete
        # rollback leaves its recovery copies intact for the owner.
        if not self.keep_stage:
            self._check_dirs()
            shutil.rmtree(self.stage)

    def _replace(self, source, dest):
        self._check_dirs()
        parent = dest.parent
        if os.rename in os.supports_dir_fd and hasattr(os, "O_DIRECTORY") and hasattr(os, "O_NOFOLLOW"):
            fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                info = os.fstat(fd)
                expected = self.root_id if parent == self.root else self.pkg_id
                if (info.st_dev, info.st_ino) != expected:
                    raise ValueError("output directory changed during publication")
                os.replace(source, dest.name, dst_dir_fd=fd)
            finally:
                os.close(fd)
        else:
            os.replace(source, dest)

    def publish(self):
        self._check_dirs()
        lock = self.root / ".rattle-pyext-output.lock"
        # Refuse another cooperating publisher rather than racing its inventory.
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        info = os.fstat(fd)
        os.close(fd)
        try:
            self._publish_locked()
        finally:
            self._check_dirs()
            current = lock.lstat()
            if (current.st_dev, current.st_ino) == (info.st_dev, info.st_ino):
                lock.unlink()

    def _publish_locked(self):
        self._check_dirs()
        new = {}
        for path in self.stage.rglob("*"):
            if path.is_dir() and not path.is_symlink():
                continue
            rel = path.relative_to(self.stage).as_posix()
            if not self._allowed(rel):
                raise ValueError(f"unexpected staged output: {rel}")
            digest = _plain_output_file(path)
            if digest is None:
                raise ValueError(f"staged output disappeared: {rel}")
            new[rel] = digest
        if not new:
            raise ValueError("no generated output")
        for rel in sorted(new):
            if _plain_output_file(self.root / rel) != self.old.get(rel):
                raise ValueError(f"refusing unowned or changed output: {rel}; choose a new output directory")
        if _plain_output_file(self.receipt) != self.receipt_hash:
            raise ValueError("output inventory changed during generation")
        receipt = self.stage / self.INVENTORY
        receipt.write_text(json.dumps({"schema": 1, "module": self.module, "crate": self.crate,
                                      "files": {**self.old, **new}}, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8", newline="\n")
        entries = [(rel, self.old.get(rel), new[rel]) for rel in sorted(new)]
        entries.append((self.INVENTORY, self.receipt_hash, _plain_output_file(receipt)))
        backup = self.stage / ".backup"
        backup.mkdir()
        done = []
        try:
            for rel, expected, digest in entries:
                self._check_dirs()
                dest = self.root / rel
                if _plain_output_file(dest) != expected:
                    raise ValueError(f"output changed during publication: {rel}")
                old_copy = backup / str(len(done))
                if expected is not None:
                    shutil.copy2(dest, old_copy)
                    if _plain_output_file(old_copy) != expected:
                        raise ValueError(f"output changed during backup: {rel}")
                self._replace(self.stage / rel, dest)
                done.append((dest, old_copy if expected is not None else None, digest))
                if _plain_output_file(dest) != digest:
                    raise ValueError(f"published output verification failed: {rel}")
        except BaseException:
            try:
                for dest, old_copy, digest in reversed(done):
                    self._check_dirs()
                    if _plain_output_file(dest) != digest:
                        raise RuntimeError(f"output changed during rollback; refusing to overwrite: {dest}")
                    if old_copy is None:
                        dest.unlink()
                    else:
                        self._replace(old_copy, dest)
            except BaseException:
                self.keep_stage = True
                raise RuntimeError(f"output rollback incomplete; recovery copies retained in {self.stage}")
            raise


def package_wheel(
    pkg_dir: Path,
    module_name: str,
    version: str,
    out_dir: Path,
    proof_meta: dict,
) -> Path:
    """Build a reproducible PEP 427 cp311-abi3 wheel using Python stdlib only."""
    dist_name = _sanitize_c_ident(module_name)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*", version):
        raise ValueError("unsupported wheel version")
    _plain_directory(pkg_dir)
    _plain_directory(out_dir)
    plat_tag = _platform_tag()
    dist_info = f"{dist_name}-{version}.dist-info"
    whl_path = out_dir / f"{dist_name}-{version}-{ABI_TAG}-{plat_tag}.whl"
    if _plain_output_file(whl_path) is not None:
        raise ValueError(f"refusing existing wheel destination: {whl_path}")

    proof_desc = (
        f"Proved via cargo rattle prove ({proof_meta.get('proof_level')}, "
        f"axioms={len(proof_meta.get('axioms', []))}, target={proof_meta.get('target')})"
        if proof_meta.get("proved")
        else "Unproved build (run `cargo rattle pyext --prove` to attach MIR/contract proof)"
    )

    metadata = (
        "Metadata-Version: 2.1\n"
        f"Name: {dist_name.replace('_', '-')}\n"
        f"Version: {version}\n"
        f"Summary: Rattle CPython abi3 extension for {dist_name} ({proof_desc})\n"
        "License: Apache-2.0\n"
        "Requires-Python: >=3.11\n"
        "\n"
        f"Proof-Status: {'proved' if proof_meta.get('proved') else 'unproved'}\n"
        f"Proof-Level: {proof_meta.get('proof_level', 'unproved')}\n"
        f"Library-SHA256: {proof_meta.get('library_sha256', '')}\n"
        "Hypotheses: RFC 0000-python-interop H1..H8\n"
    ).encode("utf-8")

    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: cargo-rattle-pyext\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {ABI_TAG}-{plat_tag}\n"
    ).encode("utf-8")

    entries: list[tuple[str, bytes]] = []
    for f in sorted(pkg_dir.rglob("*")):
        info = f.lstat()
        if (stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
            raise ValueError(f"wheel input is not a plain path: {f}")
        if stat.S_ISREG(info.st_mode) and f.suffix != ".pyc" and "__pycache__" not in f.parts:
            _plain_output_file(f)
            rel = f.relative_to(pkg_dir.parent).as_posix()
            entries.append((rel, f.read_bytes()))
    entries.append((f"{dist_info}/METADATA", metadata))
    entries.append((f"{dist_info}/WHEEL", wheel_meta))
    entries.append((f"{dist_info}/rattle_proof.json", json.dumps(proof_meta, indent=2, sort_keys=True).encode("utf-8")))

    record_lines = [_record_line(arc, data) for arc, data in entries]
    record_lines.append(f"{dist_info}/RECORD,,\n")
    record_bytes = "".join(record_lines).encode("utf-8")

    # A failed zip build leaves no partial wheel at its final name. The hard
    # link refuses collisions atomically rather than overwriting an unowned file.
    fd, temp_name = tempfile.mkstemp(prefix=".rattle-wheel-", dir=out_dir)
    os.close(fd)
    temporary = Path(temp_name)
    try:
        with zipfile.ZipFile(temporary, "w") as zf:
            for arc, data in entries:
                _write_reproducible_entry(zf, arc, data)
            _write_reproducible_entry(zf, f"{dist_info}/RECORD", record_bytes)
        os.link(temporary, whl_path)
    finally:
        temporary.unlink()
    return whl_path


def build_proof_metadata(
    module_name: str,
    version: str,
    crate_name: str,
    exports: list[dict],
    *,
    proved: bool,
    target: str = "x86_64-linux",
    axioms: list[str] | None = None,
    proof_steps: int | None = None,
    library_path: Path | None = None,
    verdict_note: str = "",
) -> dict:
    lib_sha = ""
    if library_path is not None and library_path.is_file():
        lib_sha = hashlib.sha256(library_path.read_bytes()).hexdigest()
    ax = list(axioms or [])
    all_safe_total = all((not ex["unsafe"]) and ("total" in ex["marks"]) for ex in exports)
    if proved and not ax:
        level = "A1-proved-mir-total" if all_safe_total else "A1-proved-mir"
    elif proved:
        level = "A1-proved-with-axioms"
    else:
        level = "unproved"
    return {
        "schema": "rattle-pyext-proof-v1",
        "module": module_name,
        "crate": crate_name,
        "version": version,
        "proved": bool(proved),
        "proof_level": level,
        "target": target,
        "axioms": ax,
        "proof_steps": proof_steps,
        "library_sha256": lib_sha,
        "verdict_note": verdict_note,
        "hypotheses": list(RFC_HYPOTHESES),
        "functions": [
            {
                "py_name": ex["py_name"],
                "c_name": ex["c_name"],
                "unsafe": ex["unsafe"],
                "marks": ex["marks"],
                "requires": ex["requires"],
                "ensures": ex["ensures"],
                "buffers": [{"name": b["name"], "elem": b["elem"], "writable": b["writable"], "abi": b["abi"]} for b in ex["buffers"]],
            }
            for ex in exports
        ],
    }
