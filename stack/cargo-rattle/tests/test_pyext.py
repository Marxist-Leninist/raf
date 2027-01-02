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
import tempfile
from unittest import mock
from pathlib import Path
import unittest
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

    def test_generated_output_transaction_preserves_unexpected_and_rolls_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "out"
            with self.pyext.OutputPackage(root, "demo", "demo", "0.1.0", True) as output:
                (output.stage / "_demo.c").write_text("first")
                (output.stage / "demo/__init__.py").write_text("first init")
                output.publish()
            unrelated = root / "demo/notes.txt"
            unrelated.write_text("keep me")
            receipt = root / self.pyext.OutputPackage.INVENTORY
            before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            with self.pyext.OutputPackage(root, "demo", "demo", "0.1.0", True) as output:
                (output.stage / "_demo.c").write_text("second")
                (output.stage / "demo/__init__.py").write_text("second init")
                replace = output._replace
                n = 0
                def fail_once(src, dest):
                    nonlocal n
                    n += 1
                    if n == 2:
                        raise OSError("injected failure")
                    return replace(src, dest)
                with mock.patch.object(output, "_replace", side_effect=fail_once):
                    with self.assertRaisesRegex(OSError, "injected failure"):
                        output.publish()
            self.assertEqual(before, {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()})
            self.assertEqual(unrelated.read_text(), "keep me")
            with self.pyext.OutputPackage(root, "demo", "demo", "0.1.0", True) as output:
                (output.stage / "_demo.c").write_text("second")
                (output.stage / "demo/__init__.py").write_text("second init")
                output.publish()
            self.assertEqual((root / "_demo.c").read_text(), "second")
            self.assertEqual(unrelated.read_text(), "keep me")
            self.assertIn("_demo.c", json.loads(receipt.read_text())["files"])

    def test_generated_output_rejects_collision_and_modified_owned_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "out"
            root.mkdir()
            (root / "_demo.c").write_text("mine")
            with self.pyext.OutputPackage(root, "demo", "demo", "0.1.0", True) as output:
                (output.stage / "_demo.c").write_text("generated")
                with self.assertRaisesRegex(ValueError, "unowned"):
                    output.publish()
            self.assertEqual((root / "_demo.c").read_text(), "mine")
            root2 = Path(tmp).resolve() / "out2"
            with self.pyext.OutputPackage(root2, "demo", "demo", "0.1.0", True) as output:
                (output.stage / "_demo.c").write_text("generated")
                output.publish()
            (root2 / "_demo.c").write_text("edited")
            with self.assertRaisesRegex(ValueError, "changed"):
                with self.pyext.OutputPackage(root2, "demo", "demo", "0.1.0", True):
                    pass
            self.assertEqual((root2 / "_demo.c").read_text(), "edited")

    def test_staged_wheel_excludes_unowned_and_emit_only_does_not_replace_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "out"
            with self.pyext.OutputPackage(root, "demo", "demo", "0.1.0", False) as output:
                (output.stage / "demo/__init__.py").write_text("first")
                (output.stage / "demo/libdemo.so").write_bytes(b"fixture only; not executable")
                proof = self.pyext.build_proof_metadata("demo", "0.1.0", "demo", [], proved=False)
                wheel = self.pyext.package_wheel(output.stage / "demo", "demo", "0.1.0", output.stage, proof)
                wheel_name = wheel.name
                output.publish()
            unrelated = root / "demo/notes.txt"
            unrelated.write_text("mine")
            first = (root / wheel_name).read_bytes()
            with self.pyext.OutputPackage(root, "demo", "demo", "0.1.0", False) as output:
                (output.stage / "demo/__init__.py").write_text("first")
                (output.stage / "demo/libdemo.so").write_bytes(b"fixture only; not executable")
                self.pyext.package_wheel(output.stage / "demo", "demo", "0.1.0", output.stage, proof)
                output.publish()
            self.assertEqual(first, (root / wheel_name).read_bytes())
            with zipfile.ZipFile(root / wheel_name) as zf:
                self.assertNotIn("demo/notes.txt", zf.namelist())
            self.assertEqual(unrelated.read_text(), "mine")
            with self.assertRaisesRegex(ValueError, "separate output directory"):
                with self.pyext.OutputPackage(root, "demo", "demo", "0.1.0", True):
                    pass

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
            before = whl1.read_bytes()
            with self.assertRaisesRegex(ValueError, "existing wheel"):
                self.pyext.package_wheel(pkg, "tiny_mod", "0.1.0", root / "out1", proof)
            self.assertEqual(before, whl1.read_bytes())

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
    def _output_fixture(self):
        code, _, err = self.run_in(self.work, "new", "demo", "--lib")
        self.assertEqual(code, 0, err)
        folder = self.work / "demo"
        write(folder / "src/lib.rt", '#[total]\n#[unsafe(no_mangle)]\npub extern "C" fn f(x: u64) -> u64 { x }\n')
        return folder

    def test_repeat_emit_only_preserves_unrelated_outputs_and_failed_build(self):
        folder = self._output_fixture()
        out = self.work / "generated"
        code, _, err = self.run_in(folder, "pyext", "--emit-only", "--out-dir", str(out))
        self.assertEqual(code, 0, err)
        (out / "demo/notes.txt").write_text("preserve")
        code, _, err = self.run_in(folder, "pyext", "--emit-only", "--out-dir", str(out), "--torch-ops")
        self.assertEqual(code, 0, err)
        before = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
        self.assertIn(Path("demo/_torch_ops.py"), before)
        code, _, err = self.run_in(folder, "pyext", "--out-dir", str(out), "--library", str(self.work / "absent.so"))
        self.assertNotEqual(code, 0)
        self.assertEqual(before, {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()})

    def test_output_path_refuses_directory_or_file_symlink_and_nested_non_directory(self):
        folder = self._output_fixture()
        outer = self.work / "external"
        outer.mkdir()
        sentinel = outer / "user.txt"
        sentinel.write_text("untouched")
        redirected = self.work / "redirected"
        try:
            redirected.symlink_to(outer, target_is_directory=True)
        except OSError:
            self.skipTest("symbolic links unavailable")
        code, _, err = self.run_in(folder, "pyext", "--emit-only", "--out-dir", str(redirected / "nested"))
        self.assertNotEqual(code, 0)
        self.assertEqual(list(outer.iterdir()), [sentinel])
        out = self.work / "out"
        (out / "demo").mkdir(parents=True)
        (out / "demo/__init__.py").symlink_to(sentinel)
        code, _, err = self.run_in(folder, "pyext", "--emit-only", "--out-dir", str(out))
        self.assertNotEqual(code, 0)
        self.assertEqual(sentinel.read_text(), "untouched")
        self.assertFalse((out / "_demo.c").exists())
        blocked = self.work / "file"
        blocked.write_text("do not alter")
        code, _, err = self.run_in(folder, "pyext", "--emit-only", "--out-dir", str(blocked / "nested"))
        self.assertNotEqual(code, 0)
        self.assertEqual(blocked.read_text(), "do not alter")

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
