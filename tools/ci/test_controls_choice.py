# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0
"""A word on the command line of controls.py that picks no row is an error, never "0 of 0 caught"."""
import contextlib
import io
import os
import subprocess
import sys
import unittest
from unittest import mock

import controls


class Choice(unittest.TestCase):
    def test_a_word_that_picks_no_row_is_an_error(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = controls.main(["no_such_module_anywhere"])
        self.assertEqual(code, 2)
        self.assertIn("no control matches", err.getvalue())

    def test_a_word_that_picks_rows_lists_them(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = controls.main(["--list", "test_plan"])
        self.assertEqual(code, 0)
        self.assertIn("test_plan", out.getvalue())

    def listed(self, *words):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(controls.main(["--list", *words]), 0)
        return out.getvalue().splitlines()

    def test_the_shards_together_are_every_row_and_no_row_twice(self):
        every = self.listed()
        self.assertEqual(len(every), len(controls.CONTROLS))
        for parts in (1, 2, 3, 7):
            taken = [line for part in range(1, parts + 1)
                     for line in self.listed(f"--shard={part}/{parts}")]
            self.assertEqual(sorted(taken), sorted(every), parts)
        rows = list(range(10))
        self.assertEqual([controls.shard_of(rows, f"{i}/3") for i in (1, 2, 3)],
                         [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]])

    def test_a_shard_with_no_row_fails(self):
        rows = [("a file", "old", "new", "test_x", f"test_{i}") for i in range(2)]
        err = io.StringIO()
        with mock.patch.object(controls, "CONTROLS", rows), contextlib.redirect_stderr(err):
            code = controls.main(["--shard=3/3"])
        self.assertEqual(code, 2)
        self.assertIn("nothing was run", err.getvalue())

    def test_the_last_line_names_the_shard(self):
        rows = [("a file", "old", "new", "test_x", f"test_{i}") for i in range(4)]
        for argv, last in ((["--shard=1/2"], "ci-controls: 2 of 2 caught in shard 1/2"), ([], "ci-controls: 4 of 4 caught")):
            out = io.StringIO()
            with mock.patch.object(controls, "CONTROLS", rows), contextlib.redirect_stdout(out), \
                    mock.patch.object(controls, "run", lambda row: ({row[4]}, set(), {})):
                self.assertEqual(controls.main(argv), 0)
            self.assertEqual(out.getvalue().splitlines()[-1], last)

    def test_a_shard_that_there_is_not_is_refused(self):
        for shard in ("0/3", "4/3"):
            with self.assertRaises(SystemExit, msg=shard):
                controls.main([f"--shard={shard}"])

    def test_the_shard_comes_from_the_environment_and_is_taken_out_of_it(self):
        environ = {"CONTROLS_SHARD": "2/3", "PATH": "x"}
        self.assertEqual(controls.arguments(["--list"], environ), ["--list", "--shard=2/3"])
        self.assertEqual(environ, {"PATH": "x"})
        self.assertEqual(controls.arguments(["--list"], environ), ["--list"])

    def test_the_script_itself_reads_the_shard(self):
        done = subprocess.run([sys.executable, "-B", controls.__file__, "--list"], capture_output=True, text=True,
                              env={**os.environ, "CONTROLS_SHARD": "2/3"}, check=True)
        self.assertEqual(done.stdout.splitlines(), self.listed("--shard=2/3"))

    def test_a_miss_is_named_again_at_the_end(self):
        rows = [("a file", "old", "new", "test_x", f"test_{i}") for i in range(100)]
        ran = lambda row: (set() if row[4] == "test_3" else {row[4]}, set(), {})
        out = io.StringIO()
        with mock.patch.multiple(controls, CONTROLS=rows, run=ran), contextlib.redirect_stdout(out):
            code = controls.main([])
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue().splitlines()[-2:],
                         ["MISSED  test_x.test_3 (a file): no test failed", "ci-controls: 99 of 100 caught"])

    def test_a_miss_by_another_failing_test_shows_what_it_said(self):
        rows = [("a file", "old", "new", "test_x", "test_a")]
        out = io.StringIO()
        with mock.patch.multiple(controls, CONTROLS=rows, run=lambda row: ({"test_b"}, set(), {}), SAID={rows[0]: "it said this"}), \
                contextlib.redirect_stdout(out):
            code = controls.main([])
        self.assertEqual(code, 1)
        self.assertEqual(out.getvalue().splitlines()[-4:-2],
                         ["---- test_x.test_a, the end of its output:", "it said this"])

    def test_a_miss_shows_the_test_that_was_not_to_fail(self):
        def block(name, words):
            return "=" * 70 + f"\nFAIL: {name} (test_x.T.{name})\n" + "-" * 70 + f"\n{words}\n\n"
        out = block("test_other", "why the other failed") + block("test_a", "line\n" * 40)
        out += "-" * 70 + "\nRan 2 tests in 1s\n\nFAILED (failures=2)\n"
        self.assertIn("why the other failed", controls.said_of(out, {"test_a"}))
        self.assertIn("FAILED (failures=2)", controls.said_of(out, {"test_a", "test_other"}))

    def test_a_skip_is_told_apart_on_windows_and_a_mac_and_is_a_miss_elsewhere(self):
        want, skipped = {"test_a"}, {"test_a": "'needs bash'"}
        self.assertEqual(controls.verdict(want, {"test_a"}, set(), {}, "linux")[0], "caught")
        self.assertEqual(controls.verdict(want, set(), set(), skipped, "linux")[0], "missed")
        self.assertEqual(controls.verdict(want, set(), set(), skipped, "win32"), ("skipped", "'needs bash'"))
        self.assertEqual(controls.verdict(want, set(), set(), skipped, "darwin"), ("skipped", "'needs bash'"))
        # a test that ran and did not fail is a miss, also on Windows and a Mac; so is a failure of another test
        for platform in ("win32", "darwin"):
            self.assertEqual(controls.verdict(want, set(), set(), {}, platform)[0], "missed")
            self.assertEqual(controls.verdict(want, {"test_b"}, set(), skipped, platform)[0], "missed")
            self.assertEqual(controls.verdict(want, set(), {"test_a"}, {}, platform)[0], "missed")
        # and where only one of two wanted tests was skipped, the other one ran and caught nothing
        self.assertEqual(controls.verdict({"test_a", "test_b"}, set(), set(), skipped, "darwin")[0], "missed")

    def test_each_control_has_a_folder_for_temporary_files_of_its_own(self):
        given = []

        def ran(command, **how):
            given.append(how["env"].get("TMPDIR"))
            self.assertTrue(os.path.isdir(given[-1] or os.curdir))
            return subprocess.CompletedProcess(command, 0, "", "")
        row = ("tools/ci/plan.py", "FAST_SECONDS = 240", "FAST_SECONDS = 241", "test_plan", "test_x")
        with mock.patch.object(controls, "COPY", ["tools/ci/plan.py"]), mock.patch.object(controls.subprocess, "run", ran):
            controls.run(row)
            controls.run(row)
        self.assertEqual(len(set(given)), 2, given)


if __name__ == "__main__":
    unittest.main()
