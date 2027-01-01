# Copyright 2026 The Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

"""A file that is not UTF-8 is named with what to do. Windows PowerShell 5.1 writes UTF-16 with its `>`, so that is
said by name, on every system: such a file can be copied to another one.

Run: python3 -m unittest discover -s tests -v
"""

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from test_cargo_rattle import cargo_rattle

SCRIPT = Path(__file__).resolve().parent.parent / "cargo-rattle"


class Manifest(unittest.TestCase):
    def status(self, data):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "Rattle.json").write_bytes(data)
            done = subprocess.run([sys.executable, "-I", str(SCRIPT), "status"], cwd=folder,
                                  capture_output=True, text=True, timeout=60)
        self.assertNotEqual(done.returncode, 0)
        self.assertNotIn("Traceback", done.stderr)
        self.assertNotIn("codec", done.stderr)
        return done.stderr

    def test_a_manifest_in_utf16_says_how_it_got_so(self):
        for encoding in ("utf-16", "utf-16-be"):
            mark = b"\xfe\xff" if encoding == "utf-16-be" else b""
            said = self.status(mark + '{"name": "p"}'.encode(encoding))
            self.assertIn("it is UTF-16, which the `>` of Windows PowerShell 5.1 writes: save it as UTF-8", said)

    def test_a_manifest_in_another_encoding_is_to_be_saved_as_utf8(self):
        self.assertIn("it is not UTF-8 text: save it as UTF-8", self.status(b'{"name": "\xfc"}'))


class Lock(unittest.TestCase):
    def test_lock_writes_again_over_a_lock_that_is_not_utf8(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "Rattle.json").write_text('{"packages": {}}', encoding="utf-8")
            lock = Path(folder) / "Rattle.lock.json"
            lock.write_bytes('{"version": 1}'.encode("utf-16"))
            for says in ("wrote Rattle.lock.json", "Rattle.lock.json is unchanged"):
                done = subprocess.run([sys.executable, "-I", str(SCRIPT), "lock"], cwd=folder,
                                      capture_output=True, text=True, timeout=60)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn(says, done.stdout)
            lock.read_text(encoding="utf-8")


class Source(unittest.TestCase):
    """The compiler says `error: FILE isn't UTF-8` and no more: `cargo-rattle` adds what to do."""

    def setUp(self):
        base = tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        self.folder = Path(base.name)
        (self.folder / "src").mkdir()
        (self.folder / "proofs").mkdir()
        (self.folder / "src" / "main.rt").write_bytes("fn main() {}\n".encode("utf-16"))
        (self.folder / "proofs" / "Lib.antt").write_bytes(b"-- gr\xfc\xdfe\n")
        self.crate = SimpleNamespace(name="p", deps=[], package=SimpleNamespace(folder=self.folder))
        self.project = SimpleNamespace(folder=self.folder, crates={"p": self.crate})

    def said_by(self, call):
        said = io.StringIO()
        with mock.patch.object(cargo_rattle, "IS_WINDOWS", False), \
                mock.patch.object(cargo_rattle, "cargo_dependency_help", return_value=None), \
                contextlib.redirect_stderr(said):
            call()
        return said.getvalue()

    def test_a_build_and_a_check_say_it_on_every_system(self):
        build = SimpleNamespace(seen_output=["", "error: src/main.rt isn't UTF-8\n"], project=self.project)
        said = self.said_by(lambda: cargo_rattle.Build.fail(build, self.crate))
        self.assertIn("help: src/main.rt is UTF-16, which the `>` of Windows PowerShell 5.1 writes: save it as UTF-8",
                      said)

    def test_the_help_looks_in_the_folder_of_the_crate_s_package(self):
        (self.folder / "dep" / "src").mkdir(parents=True)
        (self.folder / "dep" / "src" / "other.rt").write_bytes("fn f() {}\n".encode("utf-16"))
        self.crate.package.folder = self.folder / "dep"
        prove = SimpleNamespace(json=None, older_compiler=None, project=self.project)
        build = SimpleNamespace(seen_output=["error: src/other.rt isn't UTF-8\n"], project=self.project)
        for call in (lambda: cargo_rattle.Prove.hint(prove, (build.seen_output[0],), ["theorem", "--crate-name", "p"]),
                     lambda: cargo_rattle.Build.fail(build, self.crate)):
            self.assertIn("help: src/other.rt is UTF-16", self.said_by(call))

    def test_a_file_that_cannot_be_read_still_gets_help(self):
        build = SimpleNamespace(seen_output=["error: src/main.rt isn't UTF-8\n"], project=self.project)
        refused = PermissionError(13, "Permission denied")
        with mock.patch.object(cargo_rattle, "open", side_effect=refused, create=True):
            said = self.said_by(lambda: cargo_rattle.Build.fail(build, self.crate))
        self.assertIn("help: save src/main.rt as UTF-8, then run this again", said)

    def test_a_proof_says_it_too(self):
        prove = SimpleNamespace(json=None, older_compiler=None, project=self.project)
        said = self.said_by(lambda: cargo_rattle.Prove.hint(
            prove, ("", "error: proofs/Lib.antt isn't UTF-8\n"), ["theorem", "--crate-name", "p"]))
        self.assertIn("help: save proofs/Lib.antt as UTF-8, then run this again", said)
        self.assertNotIn("UTF-16", said)


if __name__ == "__main__":
    unittest.main()
