# Copyright 2026-2027 Rattle Foundation / RAF contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for `cargo rattle pyext`: CPython stable ABI (`abi3`) binding generation,
PEP 484 `.pyi` stubs, `torch.library.custom_op` bridge, reproducible PEP 427 wheels,
and RFC 0000-python-interop proof-gate enforcement.

Run: python3 -m unittest tests/test_pyext.py -v
"""

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from subprocess import CompletedProcess
import zipfile

from test_build import write
from test_cargo_rattle import SCRIPT, run_cargo_rattle
from test_libc_image import ForeignBase


def _load_pyext():
    p = SCRIPT.parent / "pyext.py"
    spec = importlib.util.spec_from_file_location("rattle_pyext_under_test", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PyextUnit(unittest.TestCase):
    def setUp(self):
        self.pyext = _load_pyext()

    def test_proof_status_fail_closed(self):
        from copy import deepcopy
        crate = {"name": "demo", "package": "demo", "kind": "lib", "state": "proved",
                 "axioms": [], "functions": [{"name": "identity", "state": "proved"}]}
        good = {"format": 1, "package": {"name": "demo", "version": "0.1.0"},
                "proof_target": "x86_64-linux", "crates": [crate]}
        def verify(r, rc=0):
            return self.pyext.verify_proof_status(
                CompletedProcess([], rc, json.dumps(r), ""),
                package_name="demo", version="0.1.0", crate_name="demo", target="x86_64-linux")
        axioms, selected = verify(good)
        self.assertEqual(axioms, [])
        self.assertEqual(selected, crate)
        with self.assertRaisesRegex(ValueError, "status failed"):
            verify(good, 1)
        with self.assertRaisesRegex(ValueError, "valid JSON"):
            self.pyext.verify_proof_status(
                CompletedProcess([], 0, "not JSON", ""), package_name="demo",
                version="0.1.0", crate_name="demo", target="x86_64-linux")
        for field, val in [("format", True), ("format", 2), ("crates", []),
                           ("proof_target", "x86_64-windows"), ("package", {}),
                           ("axioms", [{"crate": "unknown", "name": "assume"}]),
                           ("axioms", [{"crate": "demo", "name": None}])]:
            with self.subTest(field=field, val=val), self.assertRaises(ValueError):
                verify({**good, field: val})
        for field, value in [("state", "unproved"), ("axioms", None), ("package", "other"),
                             ("kind", "bin"), ("axioms", ["unexpected"])]:
            report = deepcopy(good)
            report["crates"][0][field] = value
            with self.subTest(field=field, val=value), self.assertRaises(ValueError):
                verify(report)
        report = deepcopy(good)
        del report["crates"][0]["axioms"]
        with self.assertRaises(ValueError):
            verify(report)
        report = deepcopy(good)
        report["crates"][0]["axioms"] = ["known_axiom"]
        report["axioms"] = [{"crate": "demo", "name": "known_axiom"}]
        self.assertEqual(verify(report)[0], ["known_axiom"])

    def test_proof_export_coverage(self):
        checked = {"functions": [{"name": "identity", "state": "proved"}]}
        exports = [{"path": "demo::identity"}]
        validate = self.pyext.verify_proof_exports
        validate(checked, exports, crate_name="demo", require_proved=True)
        for state in ("unproved", "not-compiled", "proved-up-to", None):
            with self.subTest(state=state), self.assertRaises(ValueError):
                validate({"functions": [{"name": "identity", "state": state}]},
                         exports, crate_name="demo", require_proved=True)
        known = {"axioms": ["known_axiom"], "functions": [
            {"name": "identity", "state": "proved-up-to", "up_to": ["known_axiom"]}]}
        validate(known, exports, crate_name="demo", require_proved=False)
        with self.assertRaises(ValueError):
            validate({**known, "axioms": []}, exports, crate_name="demo", require_proved=False)
        with self.assertRaises(ValueError):
            validate(known, exports, crate_name="demo", require_proved=True)
        with self.assertRaises(ValueError):
            validate(checked, [{"path": "demo::other"}], crate_name="demo", require_proved=True)
        with self.assertRaises(ValueError):
            validate(checked, [{"path": "identity"}], crate_name="demo", require_proved=True)

    def test_safe_slice_and_out_param_codegen(self):
        jsonl = "\n".join([
            json.dumps({
                "reason": "function",
                "name": "clamp_slice_u64",
                "path": "demo::clamp_slice_u64",
                "extern": "C",
                "exported": True,
                "unsafe": False,
                "marks": ["total"],
                "parameters": [
                    {"name": "src", "type": {"written": "&[u64]", "resolved": "&[u64]"}},
                    {"name": "dst", "type": {"written": "&mut [u64]", "resolved": "&mut [u64]"}},
                    {"name": "lo", "type": {"written": "u64", "resolved": "u64"}},
                    {"name": "hi", "type": {"written": "u64", "resolved": "u64"}},
                ],
                "result": {"written": "u32", "resolved": "u32"},
                "clauses": [{"kind": "ensures", "text": "result ≡ 0"}],
            }),
            json.dumps({
                "reason": "function",
                "name": "step_out",
                "path": "demo::step_out",
                "extern": "C",
                "exported": True,
                "unsafe": False,
                "marks": ["total"],
                "parameters": [
                    {"name": "x", "type": {"written": "u64", "resolved": "u64"}},
                    {"name": "out", "type": {"written": "&mut u64", "resolved": "&mut u64"}},
                ],
                "result": {"written": "u32", "resolved": "u32"},
                "clauses": [{"kind": "ensures", "text": "out.new ≡ x"}],
            }),
        ])
        raw = self.pyext.parse_contracts_jsonl(jsonl, crate_name="demo")
        self.assertEqual(len(raw), 2)
        exports = [self.pyext.analyze_export(fn) for fn in raw]
        c_src = self.pyext.generate_c_extension("demo", exports)
        self.assertIn("#define Py_LIMITED_API 0x030B0000", c_src)
        self.assertIn("typedef struct { const uint64_t *ptr; size_t len; } rattle_slice_const_u64;", c_src)
        self.assertIn("typedef struct { uint64_t *ptr; size_t len; } rattle_slice_mut_u64;", c_src)
        self.assertIn("rattle_buffers_overlap(&buf_1, &buf_0)", c_src)
        self.assertIn("fesetenv(FE_DFL_ENV)", c_src)
        self.assertIn("rattle_empty_sentinel", c_src)
        self.assertIn("rattle_parse_uint", c_src)

        pyi = self.pyext.generate_pyi_stub("demo", exports, torch_ops=True)
        self.assertIn("def clamp_slice_u64(src: Any, dst: Any, lo: int, hi: int) -> None: ...", pyi)
        self.assertIn("def step_out(x: int) -> int: ...", pyi)
        self.assertIn("def register_torch_ops(", pyi)

        torch_py = self.pyext.generate_torch_ops("demo", exports)
        self.assertIn("@torch.library.custom_op(f'{ns}::clamp_slice_u64', mutates_args=())", torch_py)
        self.assertIn(".register_fake", torch_py)
        self.assertNotIn("from __future__ import annotations", torch_py)

    def test_legacy_raw_pointer_pair_abi(self):
        fn_obj = {
            "name": "rattle_dot_f32",
            "path": "py_kernel::rattle_dot_f32",
            "extern": "C",
            "exported": True,
            "unsafe": True,
            "marks": [],
            "parameters": [
                {"name": "a", "type": {"resolved": "*const f32"}},
                {"name": "a_len", "type": {"resolved": "usize"}},
                {"name": "b", "type": {"resolved": "*const f32"}},
                {"name": "b_len", "type": {"resolved": "usize"}},
                {"name": "out", "type": {"resolved": "*mut f32"}},
            ],
            "result": {"resolved": "i32"},
            "clauses": [],
        }
        ex = self.pyext.analyze_export(fn_obj, strip_prefix="rattle_")
        self.assertEqual(ex["py_name"], "dot_f32")
        self.assertEqual(len(ex["py_args"]), 2)
        self.assertEqual(len(ex["out_params"]), 1)
        self.assertTrue(ex["is_status"])
        c_src = self.pyext.generate_c_extension("py_kernel", [ex])
        self.assertIn("extern int32_t rattle_dot_f32(const float *a, size_t a_len, const float *b, size_t b_len, float *out);", c_src)
        self.assertIn("PyFloat_FromDouble((double)(out_0))", c_src)

    def test_reproducible_wheel_packaging_and_record(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "stage" / "tiny_mod"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("# tiny\n", encoding="utf-8")
            (pkg / "__init__.pyi").write_text("x: int\n", encoding="utf-8")
            proof = self.pyext.build_proof_metadata(
                "tiny_mod", "0.1.0", "tiny_mod", [], proved=True, axioms=[],
            )
            whl1 = self.pyext.package_wheel(pkg, "tiny_mod", "0.1.0", root / "out1", proof)
            whl2 = self.pyext.package_wheel(pkg, "tiny_mod", "0.1.0", root / "out2", proof)
            self.assertEqual(whl1.read_bytes(), whl2.read_bytes(), "wheel build must be byte-reproducible")

            with zipfile.ZipFile(whl1, "r") as zf:
                rec = zf.read("tiny_mod-0.1.0.dist-info/RECORD").decode("utf-8")
                for line in rec.splitlines():
                    arc, digest, sz = line.split(",")
                    if not digest:
                        continue
                    payload = zf.read(arc)
                    self.assertEqual(int(sz), len(payload))
                    exp = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")
                    self.assertEqual(digest, exp)
                meta = zf.read("tiny_mod-0.1.0.dist-info/METADATA").decode("utf-8")
                self.assertIn("Proof-Status: proved", meta)
                self.assertIn("Hypotheses: RFC 0000-python-interop H1..H8", meta)


class PyextCLI(ForeignBase):
    def test_help_lists_options(self):
        code, out, err = run_cargo_rattle("pyext", "--help")
        self.assertEqual(code, 0, err)
        for flag in ("--prove", "--require-proved", "--wheel", "--torch-ops", "--emit-only", "--library", "--module"):
            self.assertIn(flag, out)

    def test_rejects_binary_only_package(self):
        code, _, err = self.run_in(self.work, "new", "bin_only")
        self.assertEqual(code, 0, err)
        folder = self.work / "bin_only"
        code, _, err = self.run_in(folder, "pyext", "--emit-only")
        self.assertNotEqual(code, 0)
        self.assertIn("requires a library crate", err)

    def test_prove_rejects_unbound_prebuilt_library(self):
        code, _, err = self.run_in(self.work, "new", "prebuilt", "--lib")
        self.assertEqual(code, 0, err)
        folder = self.work / "prebuilt"
        code, _, err = self.run_in(folder, "pyext", "--require-proved", "--library", "other.so",
                                   "--emit-only")
        self.assertNotEqual(code, 0)
        self.assertIn("cannot attest a prebuilt", err)

    def test_rejects_library_without_extern_c_exports(self):
        code, _, err = self.run_in(self.work, "new", "no_exports", "--lib")
        self.assertEqual(code, 0, err)
        folder = self.work / "no_exports"
        write(folder / "src/lib.rt", "pub fn internal(x: u64) -> u64 { x }\n")
        code, _, err = self.run_in(folder, "pyext", "--emit-only")
        self.assertNotEqual(code, 0)
        self.assertIn("no exported", err)

    def test_emit_only_generates_c_py_pyi_torch_and_proof_json(self):
        code, _, err = self.run_in(self.work, "new", "emit_lib", "--lib")
        self.assertEqual(code, 0, err)
        folder = self.work / "emit_lib"
        write(folder / "src/lib.rt", """
#[total]
#[unsafe(no_mangle)]
pub extern "C" fn add_one(x: u64) -> u64
    ensures { result ≡ x + 1 }
{
    x
}

#[total]
#[unsafe(no_mangle)]
pub extern "C" fn copy_u64(src: &[u64], dst: &mut [u64]) -> u32
    ensures { result ≡ 0 }
{
    0u32
}
""")
        code, _, err = self.run_in(folder, "pyext", "--emit-only", "--torch-ops")
        self.assertEqual(code, 0, err)
        out = folder / "target/debug/pyext"
        self.assertTrue((out / "_emit_lib.c").is_file())
        self.assertTrue((out / "rattle_proof.json").is_file())
        self.assertTrue((out / "emit_lib/__init__.py").is_file())
        self.assertTrue((out / "emit_lib/__init__.pyi").is_file())
        self.assertTrue((out / "emit_lib/_torch_ops.py").is_file())
        proof = json.loads((out / "rattle_proof.json").read_text(encoding="utf-8"))
        self.assertFalse(proof["proved"])
        self.assertEqual(proof["proof_level"], "unproved")
        self.assertEqual(len(proof["functions"]), 2)
        self.assertEqual(len(proof["hypotheses"]), 8)


if __name__ == "__main__":
    unittest.main()
