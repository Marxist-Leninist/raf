# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""An old Python (Ubuntu 22.04 has 3.10) is told what is needed, in one sentence, and not left with a traceback
at `import tomllib`. The words agree with those of cargo-rattle.cmd and windows/launcher.rs.

Run: python3 -m unittest discover -s tests -v
"""

import ast
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "cargo-rattle"


class OldPython(unittest.TestCase):
    def source(self):
        return SCRIPT.read_text(encoding="utf-8")

    def test_the_file_is_read_by_python_3_8_up_to_the_check(self):
        ast.parse(self.source(), feature_version=(3, 8))
        head = self.source().split("\nimport argparse\n")[0]
        imports = re.findall(r"^(?:import|from) .*$", head, re.M)
        self.assertEqual(imports, ["import sys"])  # nothing else is loaded before the version is known

    def old_python(self, path_dir):
        """Run the check as Python 3.10 with PATH holding only PATH_DIR."""
        return subprocess.run(
            [sys.executable, "-I", "-c",
             "import sys\nsys.version_info = (3, 10, 12, 'final', 0)\nsrc = open(sys.argv[1], encoding='utf-8').read()\n"
             "exec(compile(src[:src.index('\\nimport argparse\\n')], sys.argv[1], 'exec'), {'__name__': '__main__'})\n"
             "print('went on')", str(SCRIPT)],
            capture_output=True, text=True, timeout=60,
            # Windows starts no `.cmd` without SystemRoot
            env={"PATH": str(path_dir),
                 **{k: os.environ[k] for k in ("SystemRoot",) if k in os.environ}})

    def check_sentence(self, run):
        self.assertNotEqual(run.returncode, 0)
        self.assertNotIn("went on", run.stdout)
        self.assertNotIn("Traceback", run.stderr)
        self.assertEqual(len(run.stderr.strip().splitlines()), 1, run.stderr)
        for word in ("needs Python 3.11 or later", "Python 3.10.12", "any Python from 3.11 on works"):
            self.assertIn(word, run.stderr)
        self.assertNotIn("`python3.12", run.stderr)  # 3.12 is not needed, and may not be installed

    def test_python_3_10_with_no_newer_python_on_the_path_is_told_to_install_one(self):
        with tempfile.TemporaryDirectory() as empty:
            run = self.old_python(empty)
        self.check_sentence(run)
        self.assertIn("`python3.11 " if sys.platform != "win32" else "`py -3.11 ", run.stderr)
        self.assertIn("after installing one", run.stderr)

    def fake_python(self, folder, minor, status):
        """A python3.MINOR in FOLDER that does nothing and ends with STATUS (127 is what an inactive pyenv starter gives)."""
        if sys.platform == "win32":  # a command is only found with an ending, and a starter must really run
            fake = Path(folder) / ("python3.%d.cmd" % minor)
            fake.write_text("@exit /b %d\r\n" % status, encoding="utf-8")
        else:
            fake = Path(folder) / ("python3.%d" % minor)
            fake.write_text("#!/bin/sh\nexit %d\n" % status, encoding="utf-8")
            fake.chmod(0o755)

    def test_python_3_10_with_a_newer_python_on_the_path_gets_its_command(self):
        with tempfile.TemporaryDirectory() as folder:
            self.fake_python(folder, 13, 0)
            run = self.old_python(folder)
        self.check_sentence(run)
        self.assertIn("`python3.13 ", run.stderr)
        self.assertNotIn("after installing one", run.stderr)

    def test_a_newer_python_that_does_not_start_is_skipped_for_one_that_does(self):
        with tempfile.TemporaryDirectory() as folder:
            self.fake_python(folder, 13, 127)
            self.fake_python(folder, 11, 0)
            run = self.old_python(folder)
        self.check_sentence(run)
        self.assertIn("`python3.11 ", run.stderr)
        self.assertNotIn("`python3.13", run.stderr)

    def test_with_only_a_python_that_does_not_start_the_message_is_the_one_for_none_found(self):
        with tempfile.TemporaryDirectory() as folder:
            self.fake_python(folder, 13, 127)
            run = self.old_python(folder)
        self.check_sentence(run)
        self.assertIn("after installing one", run.stderr)
        self.assertNotIn("`python3.13", run.stderr)

    def test_the_command_works_from_another_folder_and_with_a_space_in_the_path(self):
        # `python3.11 cargo-rattle` looks for that file in the folder one is in, not on PATH
        for name in ("cargo-rattle", "starter.py"):
            with self.subTest(name), tempfile.TemporaryDirectory() as base:
                base = Path(base).resolve()
                (base / "a package").mkdir()
                (base / "elsewhere").mkdir()
                script = base / "a package" / "cargo-rattle"
                shutil.copyfile(SCRIPT.parent / name, script)
                self.fake_python(base / "elsewhere", 13, 0)
                run = subprocess.run(
                    [sys.executable, "-I", "-c",
                     "import sys\nsys.version_info = (3, 10, 12, 'final', 0)\nsys.argv = sys.argv[1:]\n"
                     "src = open(sys.argv[0], encoding='utf-8').read()\n"
                     "exec(compile(src, sys.argv[0], 'exec'), {'__name__': '__main__'})",
                     str(Path("..") / "a package" / "cargo-rattle")],
                    capture_output=True, text=True, timeout=60, cwd=base / "elsewhere",
                    env={"PATH": str(base / "elsewhere"),
                         **{k: os.environ[k] for k in ("SystemRoot",) if k in os.environ}})
                here = '"%s"' % script if sys.platform == "win32" else shlex.quote(str(script))
                self.assertIn("`python3.13 %s ...`" % here, run.stderr)

    def test_the_words_begin_as_those_of_the_windows_starters(self):
        start = "cargo-rattle: this needs Python 3.11 or later"
        root = SCRIPT.parent
        self.assertIn(start, (root / "windows" / "launcher.rs").read_text(encoding="utf-8"))
        self.assertIn(start, (root / "cargo-rattle.cmd").read_text(encoding="utf-8"))
        self.assertIn(start, self.source())

    def test_python_3_11_goes_on(self):
        if sys.version_info < (3, 11):
            self.skipTest("this Python is older")
        run = subprocess.run([sys.executable, "-I", str(SCRIPT), "rattle", "--help"],
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)


if __name__ == "__main__":
    unittest.main()
