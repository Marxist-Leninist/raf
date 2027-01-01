# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests of unproved.py: python3 -B tools/contracts/test_unproved.py"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unproved  # noqa: E402


def make_files(folder: str, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = os.path.join(folder, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)


CORE_BUILD = """\
load("//bazel:rules.bzl", "rattle_library")

rattle_library(
    name = "core",
    unproved = [
        "any-outline-unproved",
        "ptr-unproved",
    ],
)
"""

STD_BUILD = """\
load("//bazel:rules.bzl", "rattle_library")

rattle_library(
    name = "std",
    unproved = [
        "os-unproved",
        "process-launch",
    ],
)
"""

GPU_BUILD = """\
load("//bazel:rules.bzl", "rattle_library")

rattle_library(
    name = "gpu",
    proved = False,
)
"""

SAFE_BUILD = """\
load("//bazel:rules.bzl", "rattle_library")

rattle_library(name = "safe")
"""

FIXTURE_FILES: dict[str, str] = {
    "core/BUILD.bazel": CORE_BUILD,
    "core/src/lib.rt": "pub mod any;\npub mod ptr;\npub fn proved_fn() -> u8 { 1 }\n",
    "core/src/any.rt": "pub mod outline;\n",
    "core/src/any/outline.rt": """\
pub fn outside_inline() -> u8 { 1 }
mod unproved {
    fn inline_helper() -> u8 { 2 }
    pub fn is() -> bool { true }
    #[test]
    fn ignored_test() {}
    #[cfg(test)]
    mod tests {
        fn also_ignored() {}
    }
}
""",
    "core/src/ptr.rt": "mod unproved;\n",
    "core/src/ptr/unproved.rt": """\
// fn in_comment() {}
pub unsafe fn read_volatile() -> u8 {
    let _ = "fn in_string() {}";
    let _fp: fn(u8) -> u8 = helper_target;
    1
}
fn helper_target(x: u8) -> u8 { x }
macro_rules! by_parts {
    ($($read:ident $Part:ty),*) => {$(
        unsafe fn $read() -> $Part { 0 }
    )*};
}
by_parts!(read_u8 u8, read_u16 u16, read_u32 u32);
impl *const u8 {
    pub unsafe fn read_volatile(self) -> u8 { 0 }
}
""",
    "std/BUILD.bazel": STD_BUILD,
    "std/src/lib.rt": "pub mod os;\npub mod process;\n",
    "std/src/os.rt": "pub mod unproved;\n",
    "std/src/os.windows.rt": "pub mod unproved;\n",
    "std/src/os/unproved.rt": "pub unsafe fn fork() -> isize { 0 }\nfn raw_fork() -> isize { 0 }\n",
    "std/src/os/unproved.windows.rt": "pub unsafe fn fork() -> isize { -38 }\n",
    "std/src/process.rt": "pub mod launch;\npub mod command;\n",
    "std/src/process/command.rt": "pub fn new() {}\n",
    "std/src/process/launch.rt": "pub fn spawn() {}\n",
    "gpu/BUILD.bazel": GPU_BUILD,
    "gpu/src/lib.rt": 'extern "C" {\n    fn gpu_intrinsic() -> u32;\n}\npub fn thread_x() -> u32 { 0 }\n',
    "gpu/src/extra.windows.rt": "pub fn win_gpu_helper() -> u32 { 0 }\n",
    "safe/BUILD.bazel": SAFE_BUILD,
    "safe/src/lib.rt": "pub fn completely_proved() -> u8 { 1 }\n",
}


class UnprovedTests(unittest.TestCase):
    def run_cli(self, root: str, lockfile: str, *flags: str) -> tuple[int, str]:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = unproved.main(["--root", root, "--lockfile", lockfile, *flags])
        return code, buf.getvalue()

    def build_fixture(self) -> tuple[tempfile.TemporaryDirectory[str], str, str]:
        tmp = tempfile.TemporaryDirectory()
        root = os.path.join(tmp.name, "library")
        lockfile = os.path.join(tmp.name, "unproved.txt")
        make_files(root, FIXTURE_FILES)
        actual = unproved.scan_library(root)
        rows = [
            unproved.LockRow(crate=c, region=r, file=f, name=n, count=cnt, reason="existing exception")
            for (c, r, f, n), cnt in sorted(actual.items())
        ]
        unproved.write_text(lockfile, unproved.format_lockfile(rows))
        return tmp, root, lockfile

    def test_discovers_private_inline_macro_windows_and_proved_false(self) -> None:
        tmp, root, lockfile = self.build_fixture()
        try:
            actual = unproved.scan_library(root)
            self.assertEqual(
                actual,
                {
                    ("core", "any-outline-unproved", "any/outline.rt", "inline_helper"): 1,
                    ("core", "any-outline-unproved", "any/outline.rt", "is"): 1,
                    ("core", "ptr-unproved", "ptr/unproved.rt", "$read"): 1,
                    ("core", "ptr-unproved", "ptr/unproved.rt", "helper_target"): 1,
                    ("core", "ptr-unproved", "ptr/unproved.rt", "read_volatile"): 2,
                    ("gpu", "proved = False", "extra.windows.rt", "win_gpu_helper"): 1,
                    ("gpu", "proved = False", "lib.rt", "gpu_intrinsic"): 1,
                    ("gpu", "proved = False", "lib.rt", "thread_x"): 1,
                    ("std", "os-unproved", "os/unproved.rt", "fork"): 1,
                    ("std", "os-unproved", "os/unproved.rt", "raw_fork"): 1,
                    ("std", "os-unproved", "os/unproved.windows.rt", "fork"): 1,
                    ("std", "process-launch", "process/launch.rt", "spawn"): 1,
                },
            )
            code, _ = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 0)
        finally:
            tmp.cleanup()

    def test_growth_with_unchanged_build_file_fails(self) -> None:
        tmp, root, lockfile = self.build_fixture()
        try:
            # Add a private helper inside an existing unproved file without touching BUILD.bazel.
            os_unproved = os.path.join(root, "std/src/os/unproved.rt")
            with open(os_unproved, "a", encoding="utf-8") as f:
                f.write("fn raw_exit_group_at_once() {}\n")
            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 1)
            self.assertIn("raw_exit_group_at_once", out)
            self.assertIn("1 new/grown, 0 stale/excess", out)

            # Adding a nested fn inside a function body is also caught.
            with open(os_unproved, "w", encoding="utf-8") as f:
                f.write("pub unsafe fn fork() -> isize { fn sneaky_nested() {} 0 }\nfn raw_fork() -> isize { 0 }\n")
            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 1)
            self.assertIn("sneaky_nested", out)

            # Functions inside `const` or `static` values (including closures and parenthesized blocks) are caught.
            with open(os_unproved, "w", encoding="utf-8") as f:
                f.write(
                    "pub unsafe fn fork() -> isize { 0 }\n"
                    "fn raw_fork() -> isize { 0 }\n"
                    "const X: u8 = { fn plant_const() -> u8 { 1 } plant_const() };\n"
                    "static F: fn() = || { fn plant_static() {} };\n"
                    "const Y: u8 = ({ fn plant_paren() -> u8 { 1 } plant_paren() });\n"
                )
            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 1)
            self.assertIn("plant_const", out)
            self.assertIn("plant_static", out)
            self.assertIn("plant_paren", out)
            self.assertIn("3 new/grown, 0 stale/excess", out)

            # Negated blocks (`= !{ ... }` and `if !{ ... }`) must not be misread as macro calls.
            with open(os_unproved, "w", encoding="utf-8") as f:
                f.write(
                    "pub unsafe fn fork() -> isize {\n"
                    "    let flag = !{ fn plant_neg_let() -> bool { true } plant_neg_let() };\n"
                    "    if !{ fn plant_neg_if() -> bool { false } plant_neg_if() } { 1 } else { flag as isize }\n"
                    "}\n"
                    "fn raw_fork() -> isize { 0 }\n"
                )
            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 1)
            self.assertIn("plant_neg_let", out)
            self.assertIn("plant_neg_if", out)
            self.assertIn("2 new/grown, 0 stale/excess", out)

            # Increasing the count of an already-recorded name also fails.
            with open(os_unproved, "w", encoding="utf-8") as f:
                f.write(
                    "pub unsafe fn fork() -> isize { 0 }\n"
                    "fn raw_fork() -> isize { 0 }\n"
                    "impl u8 { fn fork() -> isize { 1 } }\n"
                )
            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 1)
            self.assertIn("grew from 1 to 2", out)
        finally:
            tmp.cleanup()

    def test_local_functions_in_type_level_const_blocks(self) -> None:
        source = """
type Buffer = [u8; { const fn size() -> usize { 4 } size() }];
struct Block {
    #[cfg(test)] scratch: [u8; { fn scratch() {} 4 }],
    data: [u8; { fn align() {} 8 }], callback: fn(u8) -> u8,
}
enum Kind {
    #[cfg(test)] Hidden = { fn hidden() {} 3 },
    One = { const fn tag() -> u8 { 1 } tag() },
}
enum State { Named { #[cfg(test)] field: [u8; { fn local() {} 1 }] } }
struct Pair(#[cfg(test)] [u8; { fn test_pair() {} 1 }], [u8; { fn pair_size() {} 3 }]);
#[cfg(test)] struct Example([u8; { fn test_only() {} 2 }]);
type Other = [u8; make!({ fn in_tokens() {} })];
struct Callback<F> where F: Fn() {
    #[cfg(test)] a: [u8; { fn disabled() {} 2 }],
    b: F,
}
struct Bounded<T> where T: Fn(u8) + Size<{ fn bound() {} 2 }> {
    #[cfg(test)] omitted: [u8; { fn not_counted() {} 1 }],
    kept: [u8; { fn width() {} 1 }],
}
"""
        with tempfile.TemporaryDirectory() as root:
            make_files(root, {"gpu/BUILD.bazel": GPU_BUILD, "gpu/src/lib.rt": source,
                              "core/BUILD.bazel": 'rattle_library(name="core", unproved=["raw"])',
                              "core/src/lib.rt": "mod raw;", "core/src/raw.rt": source})
            self.assertEqual(unproved.scan_library(root), {
                (crate, region, file, name): 1
                for crate, region, file in [("gpu", "proved = False", "lib.rt"), ("core", "raw", "raw.rt")]
                for name in ("size", "align", "tag", "pair_size", "bound", "width")
            })

    def test_level_predicates_do_not_hide_local_functions(self):
        with tempfile.TemporaryDirectory() as root:
            make_files(root, {"gpu/BUILD.bazel": GPU_BUILD, "gpu/src/lib.rt": """
fn outer<level l, level m>() -> u8 where l >= { m + 1 }, logic l
    ensures { result ≡ 1 }
{
    fn inside() -> u8 { 1 }
    inside()
}
fn next<level l>() logic l { fn other() {} other(); }
"""})
            self.assertEqual(unproved.scan_library(root), {
                ("gpu", "proved = False", "lib.rt", name): 1 for name in ("outer", "inside", "next", "other")
            })

    def test_variant_expressions_do_not_swallow_or_expose_the_next_item(self):
        source = """
enum A { #[cfg(test)] X = 8, Y = { fn a() {} 2 } }
enum B { #[cfg(test)] X = 1 << 3, Y = { fn b() {} 2 } }
enum C { X = 1 << 3, #[cfg(test)] Y = { fn test_only() {} 2 } }
enum D { V(#[cfg(test)] [u8; { fn test_only() {} 1 }]) }
enum E { #[cfg(test)] X = size::<u8, [u8; { fn test_only() {} 1 }]>(), Y = { fn e() {} 2 } }
fn h() { #[cfg(test)] let b = union as usize < 3; fn real() {} }
fn f(x: [u8; { const fn a_size() -> usize { 4 } a_size() }]) -> [u8; { fn b_size() {} 1 }] { fn body() {} }
"""
        with tempfile.TemporaryDirectory() as root:
            make_files(root, {"gpu/BUILD.bazel": GPU_BUILD, "gpu/src/lib.rt": source})
            self.assertCountEqual([key[3] for key in unproved.scan_library(root)],
                                  ["a", "b", "e", "h", "real", "f", "a_size", "b_size", "body"])
    def test_same_count_name_swap_fails(self) -> None:
        tmp, root, lockfile = self.build_fixture()
        try:
            launch = os.path.join(root, "std/src/process/launch.rt")
            with open(launch, "w", encoding="utf-8") as f:
                f.write("pub fn exec_now() {}\n")
            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 1)
            self.assertIn("unrecorded function `exec_now`", out)
            self.assertIn("stale lockfile entry `std | process-launch | process/launch.rt | spawn`", out)
            self.assertIn("1 new/grown, 1 stale/excess", out)
        finally:
            tmp.cleanup()

    def test_removal_and_excess_count_fail_and_write_shrinks_only(self) -> None:
        tmp, root, lockfile = self.build_fixture()
        try:
            # Remove one fn completely and reduce one duplicate count from 2 to 1.
            with open(os.path.join(root, "std/src/os/unproved.rt"), "w", encoding="utf-8") as f:
                f.write("pub unsafe fn fork() -> isize { 0 }\n")
            ptr_path = os.path.join(root, "core/src/ptr/unproved.rt")
            with open(ptr_path, "r", encoding="utf-8") as f:
                text = f.read()
            with open(ptr_path, "w", encoding="utf-8") as f:
                f.write(text.replace("impl *const u8 {\n    pub unsafe fn read_volatile(self) -> u8 { 0 }\n}\n", ""))

            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 1)
            self.assertIn("stale lockfile entry `std | os-unproved | os/unproved.rt | raw_fork`", out)
            self.assertIn("excess count in lockfile for `core | ptr-unproved | ptr/unproved.rt | read_volatile`", out)
            self.assertIn("0 new/grown, 2 stale/excess", out)

            # `--write` shrinks cleanly, after which `--check` passes.
            code, _ = self.run_cli(root, lockfile, "--write")
            self.assertEqual(code, 0)
            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 0)
            self.assertIn("0 new/grown, 0 stale/excess", out)

            loaded = unproved.read_lockfile(lockfile)
            assert loaded is not None
            rows, errs = loaded
            self.assertEqual(errs, [])
            by_key = {r.key: r for r in rows}
            self.assertNotIn(("std", "os-unproved", "os/unproved.rt", "raw_fork"), by_key)
            self.assertEqual(by_key[("core", "ptr-unproved", "ptr/unproved.rt", "read_volatile")].count, 1)
            self.assertEqual(by_key[("core", "ptr-unproved", "ptr/unproved.rt", "read_volatile")].reason, "existing exception")
        finally:
            tmp.cleanup()

    def test_an_unreadable_subdirectory_is_not_a_removal(self):
        tmp, root, lock = self.build_fixture()
        self.addCleanup(tmp.cleanup)
        with open(lock, encoding="utf-8") as f:
            before = f.read()

        def partial(folder, *, onerror=None):
            yield folder, ["below"], ["lib.rt"]
            if onerror:
                onerror(PermissionError("cannot read below"))

        with mock.patch.object(os, "walk", partial):
            for flag in ("--write", "--check"):
                code, text = self.run_cli(root, lock, flag)
                self.assertEqual(code, 1)
                self.assertIn("cannot read below", text)
                with open(lock, encoding="utf-8") as f:
                    self.assertEqual(f.read(), before)

    def test_a_missing_build_file_with_other_rules_left_is_not_a_removal(self):
        tmp, root, lock = self.build_fixture()
        self.addCleanup(tmp.cleanup)
        with open(lock, encoding="utf-8") as f:
            before = f.read()
        os.remove(os.path.join(root, "gpu/BUILD.bazel"))
        for flag in ("--write", "--check"):
            code, text = self.run_cli(root, lock, flag)
            self.assertEqual(code, 1)
            self.assertIn("BUILD.bazel", text)
            with open(lock, encoding="utf-8") as f:
                self.assertEqual(f.read(), before)

    def test_a_missing_locked_crate_needs_an_explicit_removal(self):
        tmp, root, lock = self.build_fixture()
        self.addCleanup(tmp.cleanup)
        with open(lock, "rb") as f:
            before = f.read()
        make_files(root, {"gpu/BUILD.bazel": ""})
        for damage in ("empty rule", "missing crate"):
            with self.subTest(damage=damage):
                if damage == "missing crate":
                    os.rename(os.path.join(root, "gpu"), os.path.join(tmp.name, "elsewhere"))
                code, text = self.run_cli(root, lock, "--write")
                self.assertEqual(code, 1)
                self.assertIn("locked crate(s): gpu", text)
                with open(lock, "rb") as f:
                    self.assertEqual(f.read(), before)
        make_files(root, {"gpu/BUILD.bazel": 'rattle_library(name="gpu")', "gpu/src/lib.rt": "pub fn checked() {}"})
        self.assertEqual(self.run_cli(root, lock, "--write")[0], 0)
        rows, errors = unproved.read_lockfile(lock)
        self.assertFalse(errors)
        self.assertEqual({row.crate for row in rows}, {"core", "std"})
    def test_incomplete_input_cannot_shrink_the_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "library")
            os.mkdir(root)
            lockfile = os.path.join(tmp, "lock")
            original = "gpu | proved = False | lib.rt | f | 1 | keep\n"
            make_files(tmp, {"lock": original})
            for files, message in [({}, "no rattle_library"), ({"gpu/BUILD.bazel": "bad("}, "BUILD.bazel:1"),
                                   ({"gpu/BUILD.bazel": GPU_BUILD}, "src"), ({"gpu/src/notes": "x"}, "no source")]:
                make_files(root, files)
                for flag in ("--check", "--write"):
                    code, text = self.run_cli(root, lockfile, flag)
                    self.assertEqual(code, 1)
                    self.assertIn(message, text)
                    with open(lockfile, encoding="utf-8") as f:
                        self.assertEqual(f.read(), original)
            # An actual library with no remaining exceptions is different.
            make_files(root, {"gpu/src/lib.rt": "pub struct Token;"})
            self.assertEqual(self.run_cli(root, lockfile, "--write")[0], 0)
            self.assertEqual(unproved.read_lockfile(lockfile), ([], []))

    def test_write_never_adds_entries_or_raises_counts(self) -> None:
        tmp, root, lockfile = self.build_fixture()
        try:
            # Simultaneously remove `raw_fork` AND add `brand_new` AND raise `spawn` from 1 to 2.
            with open(os.path.join(root, "std/src/os/unproved.rt"), "w", encoding="utf-8") as f:
                f.write("pub unsafe fn fork() -> isize { 0 }\nfn brand_new() {}\n")
            with open(os.path.join(root, "std/src/process/launch.rt"), "a", encoding="utf-8") as f:
                f.write("impl u8 { fn spawn() {} }\n")

            code, out = self.run_cli(root, lockfile, "--write")
            self.assertEqual(code, 1)
            self.assertIn("brand_new", out)
            self.assertIn("must be added manually with a reason", out)

            loaded = unproved.read_lockfile(lockfile)
            assert loaded is not None
            rows, errs = loaded
            self.assertEqual(errs, [])
            by_key = {r.key: r for r in rows}
            # Stale entry was shrunk away, but neither growth item was added or raised.
            self.assertNotIn(("std", "os-unproved", "os/unproved.rt", "raw_fork"), by_key)
            self.assertNotIn(("std", "os-unproved", "os/unproved.rt", "brand_new"), by_key)
            self.assertEqual(by_key[("std", "process-launch", "process/launch.rt", "spawn")].count, 1)

            # `--write` also refuses when the lockfile does not exist.
            missing = os.path.join(tmp.name, "missing.txt")
            code, out = self.run_cli(root, missing, "--write")
            self.assertEqual(code, 1)
            self.assertIn("only shrink an existing lockfile", out)
            self.assertFalse(os.path.exists(missing))
        finally:
            tmp.cleanup()

    def test_lockfile_requires_reasons_and_sorted_order(self) -> None:
        tmp, root, lockfile = self.build_fixture()
        try:
            with open(lockfile, encoding="utf-8") as f:
                lines = f.read().splitlines()
            header = [l for l in lines if l.startswith("#")]
            body = [l for l in lines if l.strip() and not l.startswith("#")]

            # Unsorted lockfile fails.
            unproved.write_text(lockfile, "\n".join(header + [body[1], body[0]] + body[2:]) + "\n")
            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 1)
            self.assertIn("not sorted", out)

            # Missing reason fails.
            no_reason = body[0].rsplit("|", 1)[0] + "|   "
            unproved.write_text(lockfile, "\n".join(header + [no_reason] + body[1:]) + "\n")
            code, out = self.run_cli(root, lockfile, "--check")
            self.assertEqual(code, 1)
            self.assertIn("missing reason", out)
        finally:
            tmp.cleanup()

    def test_unmatched_unproved_module_in_build_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "library")
            make_files(
                root,
                {
                    "demo/BUILD.bazel": 'load("//bazel:rules.bzl", "rattle_library")\nrattle_library(name = "demo", unproved = ["does-not-exist"])\n',
                    "demo/src/lib.rt": "pub fn ok() {}\n",
                },
            )
            with self.assertRaisesRegex(ValueError, "not found in src/: does-not-exist"):
                unproved.scan_library(root)

    def test_a_declared_child_cannot_disappear_from_the_lock(self):
        for declaration, path in [('mod child;', 'outer/child.rt'),
                                  ('#[path = "other.rs"] mod child;', 'other.rs'),
                                  ('mod child;', 'outer/child.windows.rt')]:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                root = os.path.join(tmp, "library")
                lock = os.path.join(tmp, "lock")
                original = f"demo | outer | {path} | leaf | 1 | still declared\n"
                make_files(tmp, {"lock": original})
                make_files(root, {
                    "demo/BUILD.bazel": 'rattle_library(name="demo", unproved=["outer"])',
                    "demo/src/lib.rt": "mod outer;",
                    "demo/src/outer.rt": declaration,
                })
                for flag in ("--write", "--check"):
                    code, text = self.run_cli(root, lock, flag)
                    self.assertEqual(code, 1)
                    self.assertIn("outer::child", text)
                    with open(lock, encoding="utf-8") as f:
                        self.assertEqual(f.read(), original)

                make_files(root, {"demo/src/" + path: "fn leaf() {}"})
                self.assertEqual(self.run_cli(root, lock, "--check")[0], 0)
                # Removing the declaration, rather than losing its file, retires the row.
                make_files(root, {"demo/src/outer.rt": "#[cfg(test)] mod tests;"})
                self.assertEqual(self.run_cli(root, lock, "--write")[0], 0)
                self.assertEqual(unproved.read_lockfile(lock), ([], []))

    def test_each_cfg_path_and_each_whole_crate_child_needs_a_source(self):
        for build, region, source in [
            ('rattle_library(name="gpu", unproved=["x"])', 'x',
             '#[cfg(unix)] #[path = "l.rt"] mod x;\n#[cfg(windows)] #[path = "w.rt"] mod x;'),
            (GPU_BUILD, 'proved = False', 'mod l;\nmod w;'),
        ]:
            with self.subTest(region=region), tempfile.TemporaryDirectory() as tmp:
                root = os.path.join(tmp, "library")
                lock = os.path.join(tmp, "lock")
                original = "".join(f"gpu | {region} | {file}.rt | leaf | 1 | keep\n" for file in ("l", "w"))
                make_files(tmp, {"lock": original})
                make_files(root, {"gpu/BUILD.bazel": build, "gpu/src/lib.rt": source,
                                  "gpu/src/l.rt": "fn leaf() {}"})
                for flag in ("--write", "--check"):
                    code, text = self.run_cli(root, lock, flag)
                    self.assertEqual(code, 1)
                    self.assertIn("missing source", text)
                    with open(lock, encoding="utf-8") as f:
                        self.assertEqual(f.read(), original)
                make_files(root, {"gpu/src/w.rt": "fn leaf() {}"})
                self.assertEqual(self.run_cli(root, lock, "--check")[0], 0)

    def test_a_cfg_sibling_cannot_stand_in_for_a_missing_ancestor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "library")
            lock = os.path.join(tmp, "lock")
            original = ("demo | mid-leaf | l.rt | a | 1 | keep\n"
                        "demo | mid-leaf | w.rt | b | 1 | keep\n")
            make_files(tmp, {"lock": original})
            make_files(root, {
                "demo/BUILD.bazel": 'rattle_library(name="demo", unproved=["mid-leaf"])',
                "demo/src/lib.rt": '#[cfg(unix)] #[path = "l.rt"] mod mid;\n'
                                   '#[cfg(windows)] #[path = "w.rt"] mod mid;\nmod middle;',
                "demo/src/l.rt": "mod leaf { fn a() {} }",
            })
            for flag in ("--check", "--write"):
                code, text = self.run_cli(root, lock, flag)
                self.assertEqual(code, 1)
                self.assertIn("missing source for unproved module mid", text)
                with open(lock, encoding="utf-8") as f:
                    self.assertEqual(f.read(), original)

            # `middle` is not on the path to mid::leaf. Its absence is a
            # build concern, not grounds for rejecting this inventory.
            make_files(root, {"demo/src/w.rt": "mod leaf { fn b() {} }"})
            for flag in ("--check", "--write"):
                code, text = self.run_cli(root, lock, flag)
                self.assertEqual(code, 0, text)
            self.assertEqual(len(unproved.read_lockfile(lock)[0]), 2)

    def test_aliases_in_a_whole_crate_do_not_double_count_a_file(self):
        with tempfile.TemporaryDirectory() as root:
            make_files(root, {"gpu/BUILD.bazel": GPU_BUILD,
                              "gpu/src/lib.rt": 'mod leaf; #[path = "leaf.rt"] mod alias;',
                              "gpu/src/leaf.rt": "fn f() {}",
                              "gpu/src/extra.rs": "fn other() {}"})
            self.assertEqual(unproved.scan_library(root), {
                ("gpu", "proved = False", "leaf.rt", "f"): 1,
                ("gpu", "proved = False", "extra.rs", "other"): 1,
            })

    def test_nested_submodule_inside_unproved_module_is_covered(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "library")
            make_files(
                root,
                {
                    "demo/BUILD.bazel": 'load("//bazel:rules.bzl", "rattle_library")\nrattle_library(name = "demo", unproved = ["outer"])\n',
                    "demo/src/lib.rt": "mod outer;\n",
                    "demo/src/outer.rt": "mod child;\nmod rs_child;\nfn top() {}\n",
                    "demo/src/outer/child.rt": "fn leaf() {}\n",
                    "demo/src/outer/child.windows.rt": "fn win_leaf() {}\n",
                    "demo/src/outer/rs_child.rs": "fn rs_leaf() {}\n",
                },
            )
            self.assertEqual(
                unproved.scan_library(root),
                {
                    ("demo", "outer", "outer.rt", "top"): 1,
                    ("demo", "outer", "outer/child.rt", "leaf"): 1,
                    ("demo", "outer", "outer/child.windows.rt", "win_leaf"): 1,
                    ("demo", "outer", "outer/rs_child.rs", "rs_leaf"): 1,
                },
            )

    def test_inline_path_attribute_selects_its_own_directory(self):
        with tempfile.TemporaryDirectory() as root:
            make_files(root, {
                "demo/BUILD.bazel": 'rattle_library(name="demo", unproved=["outer"])',
                "demo/src/lib.rt": "mod outer;",
                "demo/src/outer.rs": '#[path = "v2"] mod api { mod raw; #[path = r"read.rs"] mod reader; }',
                "demo/src/v2/raw.rs": "fn raw() {}",
                "demo/src/v2/read.rs": "fn read() {}",
                "demo/src/read.rs": "fn unrelated() {}",
            })
            self.assertEqual(unproved.scan_library(root), {
                ("demo", "outer", "v2/read.rs", "read"): 1,
                ("demo", "outer", "v2/raw.rs", "raw"): 1,
            })
    def test_edge_cases_from_review_hardening(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Missing --root fails rather than erasing the lockfile on --write.
            missing_root = os.path.join(tmp, "does_not_exist")
            lockfile = os.path.join(tmp, "unproved.txt")
            unproved.write_text(lockfile, unproved.HEADER + "demo | x | x.rt | f | 1 | keep\n")
            code, out = self.run_cli(missing_root, lockfile, "--write")
            self.assertEqual(code, 1)
            self.assertIn("does not exist", out)
            with open(lockfile, encoding="utf-8") as f:
                self.assertIn("demo | x | x.rt | f | 1 | keep", f.read())

            # Aliased load, array impl header, non-test cfg(testing), and #[path] children.
            root = os.path.join(tmp, "library")
            make_files(
                root,
                {
                    "demo/BUILD.bazel": 'load("//bazel:rules.bzl", lib = "rattle_library")\nlib(name = "demo", unproved = ["u"])\n',
                    "demo/src/lib.rt": '#[path = "custom/entry.rt"]\nmod u;\n',
                    "demo/src/custom/entry.rt": (
                        "mod sub;\n"
                        "trait Tr { fn arr_fn(); }\n"
                        "impl Tr for [u8; 1] { fn arr_fn() {} }\n"
                        "#[cfg(testing)]\n"
                        "fn kept_cfg_testing() {}\n"
                    ),
                    "demo/src/custom/sub.rt": "fn from_path_child() {}\n",
                },
            )
            self.assertEqual(
                unproved.scan_library(root),
                {
                    ("demo", "u", "custom/entry.rt", "arr_fn"): 2,
                    ("demo", "u", "custom/entry.rt", "kept_cfg_testing"): 1,
                    ("demo", "u", "custom/sub.rt", "from_path_child"): 1,
                },
            )

            # Keyword unpacking (`**`) in rattle_library(...) is rejected.
            bad_root = os.path.join(tmp, "bad_library")
            make_files(
                bad_root,
                {
                    "demo/BUILD.bazel": 'load("//bazel:rules.bzl", "rattle_library")\nrattle_library(name = "demo", **{"proved": False})\n',
                    "demo/src/lib.rt": "fn f() {}\n",
                },
            )
            with self.assertRaisesRegex(ValueError, "keyword unpacking"):
                unproved.scan_library(bad_root)

    def test_real_repository_lockfile_is_clean(self) -> None:
        code, out = self.run_cli(unproved.LIBRARY, unproved.LOCKFILE, "--check")
        self.assertEqual(code, 0, out)
        self.assertIn("0 new/grown, 0 stale/excess", out)


if __name__ == "__main__":
    unittest.main()
