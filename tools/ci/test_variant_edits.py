#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
import contextlib
import io
import pathlib
import shutil
import subprocess
import tempfile
import unittest

import variant_edits

MAIN = '''programs=${VARIANTS:-"quadratic library_callers"}
source "$scripts/library_variants.sh"
check_quadratic() {
    :
}
'''
LIBRARY = '''refuses() {
    echo "$1 proves, and shouldn't"
    return 1
}
check_library_callers() {
    check_unchecked
}
check_unchecked() {
    edit core/src/a.rt 'one' 'two'
    refuses core a
    false
}
check_moves() {
    local source=core/src/a.rt
    edit $source 'three
four' 'five'
    edit $source 'five' 'six'
    refuses core b
}
'''
NIGHTLY = '''        include:
          - shard: 1
            groups: "moves"
'''


@unittest.skipUnless(shutil.which("bash"), "bash is not installed")
class VariantEdits(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.write(variant_edits.PROGRAMS + "/variants.sh", MAIN)
        self.write(variant_edits.PROGRAMS + "/library_variants.sh", LIBRARY)
        self.write(variant_edits.NIGHTLY, NIGHTLY)
        self.write("rattle/library/core/src/a.rt", "one\nthree\nfour\n")

    def write(self, path, text):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8", newline="\n")

    def check(self):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            status = variant_edits.main(["--root", str(self.root)])
        return status, said.getvalue()

    def test_edits_that_find_their_text_pass(self):
        status, said = self.check()
        self.assertEqual(status, 0, said)
        self.assertIn("0 without their text", said)
        self.assertEqual((self.root / "rattle/library/core/src/a.rt").read_text(), "one\nthree\nfour\n")

    def test_a_text_that_left_is_named(self):
        self.write("rattle/library/core/src/a.rt", "one\nthree and four\n")
        status, said = self.check()
        self.assertEqual(status, 1, said)
        self.assertIn("moves: core/src/a.rt does not have: three", said)

    def test_a_link_written_as_a_file_is_followed(self):
        self.write("rattle/third_party/a.rt", "one\nthree\nfour\n")
        self.write("rattle/library/core/src/a.rt", "../../../third_party/a.rt")
        status, said = self.check()
        self.assertEqual(status, 0, said)

    def test_an_edit_replaces_every_copy_of_its_text_and_takes_the_new_one_as_it_is(self):
        self.write("rattle/library/core/src/a.rt", "one one\n")
        self.write(variant_edits.PROGRAMS + "/library_variants.sh", r"""check_moves() {
    edit core/src/a.rt 'one' 'a&b\c'
    edit core/src/a.rt 'a&b\c a&b\c' 'z'
    edit core/src/a.rt 'one' 'x'
}
""")
        status, said = self.check()
        self.assertEqual(status, 1, said)
        self.assertIn("moves: core/src/a.rt does not have: one", said)
        self.assertIn("3 edits, 1 without their text", said)

    def test_a_file_that_left_is_named(self):
        (self.root / "rattle/library/core/src/a.rt").unlink()
        status, said = self.check()
        self.assertEqual(status, 1, said)
        self.assertIn("no file core/src/a.rt", said)

    def test_a_script_that_edits_nothing_fails(self):
        self.write(variant_edits.PROGRAMS + "/library_variants.sh", "check_moves() {\n    :\n}\n")
        status, said = self.check()
        self.assertEqual(status, 1, said)

    def test_a_group_that_no_shard_runs_is_named(self):
        self.write(variant_edits.NIGHTLY, '            groups: ""\n')
        status, said = self.check()
        self.assertEqual(status, 1, said)
        self.assertIn("no shard runs the variant group moves", said)

    def test_a_shard_that_names_no_group_of_the_night_is_named(self):
        self.write(variant_edits.NIGHTLY, '            groups: "moves quadratic moves"\n')
        status, said = self.check()
        self.assertEqual(status, 1, said)
        self.assertIn("quadratic is not a variant group that needs a shard", said)
        self.assertIn("moves runs twice", said)

def grep_knows_p():
    """library_variants.sh reads the errors with `grep -oP`, which the grep of macOS does not have."""
    return bool(shutil.which("bash")) and subprocess.run(["bash", "-c", "echo x | grep -qP x"], capture_output=True).returncode == 0


@unittest.skipUnless(grep_knows_p(), "needs bash and a grep with -P")
class Refuses(unittest.TestCase):
    """The real `refuses` of library_variants.sh, with a build that only prints."""

    def refuses(self, said):
        script = pathlib.Path(__file__).resolve().parents[2] / variant_edits.PROGRAMS / "library_variants.sh"
        with tempfile.TemporaryDirectory() as folder:
            (pathlib.Path(folder) / "said").write_text(said, encoding="utf-8", newline="\n")
            harness = ('set -euo pipefail; work=$1; source "$2"; restore() { :; }; '
                       'build_crate() { cat "$work/said" >&2; return 1; }; refuses core mem-a')
            return subprocess.run(["bash", "-c", harness, "refuses", pathlib.Path(folder).as_posix(), script.as_posix()],
                                  capture_output=True, text=True, encoding="utf-8")

    def test_errors_the_compiler_printed_in_full_pass(self):
        done = self.refuses("error: `mem-a` has goals\nfound 1 error\n")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_errors_the_compiler_only_counted_fail(self):
        done = self.refuses("error: `mem-a` has goals\nfound 2 errors\n")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("printed only some of its 2 errors", done.stdout)


if __name__ == "__main__":
    unittest.main()
