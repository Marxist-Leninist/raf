# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

"""A command that a full disk or Ctrl+C stops leaves the old Rattle.json, lock file or archive, whole.

A limit on the size of a file stands in for the full disk: the system writes up to it and then refuses, as a disk does.

Run: python3 -m unittest discover -s tests -v
"""

import contextlib
import errno
import io
import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from test_cargo_rattle import SCRIPT, _cwd, cargo_rattle, run_cargo_rattle


def said():
    return contextlib.redirect_stderr(io.StringIO())


class Folders(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.prog = self.dir / "prog"
        (self.prog / "src").mkdir(parents=True)
        self.manifest = self.prog / "Rattle.json"
        self.write({"name": "app", "version": "0.1.0", "crates": {"app": {"path": "."}}, "packages": {}})
        (self.prog / "src/lib.rt").write_text("pub fn f() {}\n")
        dep = self.dir / "dep"
        dep.mkdir()
        (dep / "Rattle.json").write_text(json.dumps(
            {"name": "dep", "version": "0.1.0", "crates": {"dep": {"path": "."}}}))

    def write(self, data, **how):
        self.manifest.write_text(json.dumps(data, indent=2, **how) + "\n", encoding="utf-8")

    def run_here(self, *argv, status=0):
        with _cwd(self.prog):
            code, out, err = run_cargo_rattle(*argv)
        self.assertEqual(code, status, err)
        return out + err

    def names(self):
        return sorted(p.name for p in self.prog.iterdir())


@unittest.skipIf(os.name == "nt", "Windows has no limit on the size of a file")
class CutShort(Folders):
    def cut(self, limit, *argv):
        """Runs a command that can write no more than LIMIT bytes to a file, and gives what it says."""
        import resource
        done = subprocess.run([sys.executable, "-B", str(SCRIPT), *argv], cwd=self.prog, capture_output=True, text=True,
                              preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit)))
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertIn("File too large", done.stderr)  # it is this that stopped it
        return done.stderr

    def test_a_manifest_that_could_not_be_written_whole_is_the_old_one(self):
        self.write({"name": "app", "version": "0.1.0", "description": "x" * 4096, "packages": {}})
        old, names = self.manifest.read_bytes(), self.names()
        self.cut(4096, "add", "--path", "../dep")
        self.assertEqual(self.manifest.read_bytes(), old)
        self.assertEqual(self.names(), names)

    def test_a_new_manifest_that_could_not_be_written_whole_is_not_left(self):
        self.manifest.unlink()
        self.cut(40, "add", "--path", "../dep")
        self.assertEqual(self.names(), ["src"])

    def test_an_archive_that_could_not_be_written_whole_is_the_old_one(self):
        self.run_here("pack")
        archive = self.prog / "app-0.1.0.zip"
        old, names = archive.read_bytes(), self.names()
        (self.prog / "src/data.rt").write_text("// data\n" * 1000)
        self.cut(4096, "pack")
        self.assertEqual(archive.read_bytes(), old)
        self.assertEqual(self.names(), names)


class Archive(Folders):
    def test_one_that_is_too_large_is_not_written(self):
        self.run_here("pack")
        archive = self.prog / "app-0.1.0.zip"
        size, old = archive.stat().st_size, archive.read_bytes()
        (self.prog / "src/caf\u00e9.rt").write_text("// data\n")
        archive.unlink()
        with mock.patch.object(cargo_rattle, "MOST_BYTES", size):
            told = self.run_here("pack", status=1)
        self.assertFalse(archive.exists())
        archive.write_bytes(old)
        with mock.patch.object(cargo_rattle, "MOST_BYTES", size):
            self.run_here("pack", status=1)
        self.assertEqual(archive.read_bytes(), old)
        self.run_here("pack")  # and the size that it said is the one of the archive
        self.assertIn("app-0.1.0.zip would be %d bytes; a package can have %d" % (archive.stat().st_size, size), told)
        self.assertIn("app-0.1.0/src/caf\u00e9.rt", zipfile.ZipFile(archive).namelist())
        with mock.patch.object(cargo_rattle, "MOST_BYTES", archive.stat().st_size):
            self.run_here("pack")  # as large as it can be


class InPlace(Folders):
    def test_the_file_keeps_its_mode(self):
        self.manifest.chmod(0o640)
        self.run_here("add", "--path", "../dep")
        self.assertIn("dep", self.manifest.read_text())
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(self.manifest.stat().st_mode), 0o640)

    def test_a_new_file_has_the_mode_that_any_new_file_gets(self):
        self.manifest.unlink()
        with mock.patch.object(os, "fsync", side_effect=AssertionError):  # and it is written once
            self.run_here("add", "--path", "../dep")
        self.assertEqual(self.manifest.stat().st_mode, (self.prog / "src/lib.rt").stat().st_mode)

    def test_a_second_name_of_the_file_stays_one(self):
        other = self.dir / "other.json"
        os.link(self.manifest, other)
        self.run_here("add", "--path", "../dep")
        self.assertTrue(os.path.samefile(self.manifest, other))
        self.assertIn("dep", other.read_text())

    def test_a_folder_that_takes_no_new_file_is_not_in_the_way(self):
        for number in (errno.EACCES, errno.EPERM, errno.EROFS, errno.ENOSPC, errno.ENAMETOOLONG, errno.ENOENT):
            self.manifest.write_text("old")
            with mock.patch("builtins.open", side_effect=OSError(number, "", "room")) as made:
                cargo_rattle.write_plain(self.manifest, "new")
            made.assert_called_once()
            self.assertEqual(self.manifest.read_text(), "new")

    def test_a_file_from_another_disk_does_not_need_room_on_that_of_its_folder(self):
        real, full = os.lstat, OSError(errno.ENOSPC, "No space left on device")

        def lstat(path, **how):
            found = real(path, **how)
            fields = {name: getattr(found, name) for name in dir(found) if name.startswith("st_")}
            fields["st_dev"] += Path(path) == self.manifest
            return types.SimpleNamespace(**fields)
        with mock.patch.object(os, "lstat", lstat), mock.patch.object(os, "fsync", side_effect=full):
            cargo_rattle.write_plain(self.manifest, "new")
        self.assertEqual(self.manifest.read_text(), "new")

    def test_it_stays_the_same_file_and_nothing_is_beside_it(self):
        inode, names = self.manifest.stat().st_ino, self.names()
        self.run_here("add", "--path", "../dep")
        self.assertEqual((self.manifest.stat().st_ino, self.names()), (inode, names))

    def test_a_full_disk_is_found_before_the_old_text_is_touched(self):
        full, sizes, names = OSError(errno.ENOSPC, "No space left on device"), [], self.names()

        def fsync(number):
            sizes.append(os.fstat(number).st_size)
            raise full
        with mock.patch.object(os, "fsync", fsync), self.assertRaises(OSError) as found, \
                mock.patch.object(Path, "write_bytes", side_effect=AssertionError):
            cargo_rattle.write_plain(self.manifest, "new")
        self.assertIs(found.exception, full)
        self.assertEqual((full.filename, sizes, self.names()), (str(self.manifest), [3], names))

    def test_pack_passes_over_what_a_kill_leaves(self):
        """The process ends in the middle, with nothing that Python would still do."""
        script = ("import runpy, os, sys; os.fsync = lambda _: os._exit(9); sys.argv = sys.argv[1:]; "
                  "runpy.run_path(sys.argv[0], run_name='__main__')")
        done = subprocess.run([sys.executable, "-B", "-c", script, str(SCRIPT), "add", "--path", "../dep"], cwd=self.prog)
        self.assertEqual((done.returncode, len(self.names())), (9, 3))
        [left] = set(self.names()) - {"Rattle.json", "src"}
        self.assertEqual(Path(left).suffix, "")  # `prove` and Bazel stop at a `.bzl`, and read some others
        self.assertNotIn("dep", self.manifest.read_text())
        self.run_here("pack")
        self.assertEqual(sorted(zipfile.ZipFile(self.prog / "app-0.1.0.zip").namelist()),
                         ["app-0.1.0/Rattle.json", "app-0.1.0/src/lib.rt"])

    def test_a_write_that_fails_puts_the_old_text_back(self):
        real = Path.write_bytes
        for kind in (lambda: OSError(errno.ENOSPC, "No space left on device"), KeyboardInterrupt):
            for again in (True, False):
                why, calls = kind(), []

                def half(path, data):
                    calls.append(data)
                    if len(calls) == 1 or not again:
                        real(path, data[:3])
                        raise why if len(calls) == 1 else OSError(errno.EIO, "Input/output error")
                    return real(path, data)
                self.manifest.write_text("the old one")
                with mock.patch.object(Path, "write_bytes", half), self.assertRaises(type(why)) as found, said() as err:
                    cargo_rattle.write_plain(self.manifest, "new text")
                self.assertIs(found.exception, why)
                self.assertEqual(err.getvalue(), "" if again else self.not_whole())
                self.assertEqual(self.manifest.read_text(), "the old one" if again else "the")
                self.assertEqual(calls, [b"new text", b"the old one"])
        with mock.patch.object(Path, "read_bytes", side_effect=PermissionError(errno.EACCES, "")), \
                mock.patch.object(Path, "write_bytes", side_effect=[why]), self.assertRaises(KeyboardInterrupt), said() as err:
            cargo_rattle.write_plain(self.manifest, "new text")  # it could not be read, so nothing is put back
        self.assertEqual(err.getvalue(), self.not_whole())

    def not_whole(self):
        return ("note: %s is not whole: the write stopped in the middle, and what was there before could not be put back\n"
                % self.manifest)

    def test_a_new_file_that_is_cut_and_stays_is_told(self):
        def half(path, data):
            path.touch()
            raise OSError(errno.ENOSPC, "No space left on device")
        self.manifest.unlink()
        with mock.patch.object(Path, "write_bytes", half), self.assertRaises(OSError), said() as err:
            cargo_rattle.write_plain(self.manifest, "new")
        self.assertEqual((err.getvalue(), self.manifest.exists()), ("", False))
        with mock.patch.object(Path, "write_bytes", half), self.assertRaises(OSError), said() as err, \
                mock.patch.object(Path, "unlink", side_effect=OSError(errno.EIO, "Input/output error")):
            cargo_rattle.write_plain(self.manifest, "new")
        self.assertEqual(err.getvalue(), "note: %s is not whole: the write stopped in the middle, and the file could not be "
                                         "removed\n" % self.manifest)

    def test_a_note_that_nobody_can_read_does_not_hide_the_first_error(self):
        class Full(io.StringIO):
            def write(self, text):
                raise OSError(errno.EIO, "Input/output error")
        why = OSError(errno.ENOSPC, "No space left on device")
        with mock.patch.object(Path, "write_bytes", side_effect=[why, why]), contextlib.redirect_stderr(Full()), \
                self.assertRaises(OSError) as found:
            cargo_rattle.write_plain(self.manifest, "new")
        self.assertIs(found.exception, why)

    def test_a_folder_that_is_too_large_is_refused_before_it_is_read(self):
        big = self.prog / "src/big.bin"
        for size in ((32 << 20) + 1, 32 << 20):  # the second one only with src/lib.rt
            with open(big, "wb") as f:
                f.truncate(size)
            others = sum(p.stat().st_size for p in (self.prog / "src").iterdir()) - size
            with mock.patch.object(cargo_rattle, "_packed_bytes", side_effect=AssertionError("it was read")):
                self.assertIn("app-0.1.0.zip would be over %d bytes; a package can have %d" % (size + others, 32 << 20),
                              self.run_here("pack", status=1))
        self.assertFalse((self.prog / "app-0.1.0.zip").exists())

    def test_a_big_file_with_the_name_of_the_archive_is_not_read(self):
        archive, read, real = self.prog / "app-0.1.0.zip", [], Path.read_bytes
        for size, times in ((32 << 20, 2), ((32 << 20) + 1, 1)):  # once for the sha256 of the new one
            with open(archive, "wb") as f:
                f.truncate(size)
            with mock.patch.object(Path, "read_bytes", lambda path: (read.append(path.name), real(path))[1]):
                self.run_here("pack")
            self.assertEqual(read.count(archive.name), times)
            self.assertTrue(zipfile.is_zipfile(archive))
            read.clear()

    def test_a_signal_that_is_ignored_does_not_hide_the_next(self):
        self.addCleanup(signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, signal.SIG_IGN))
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        with self.assertRaises(KeyboardInterrupt), cargo_rattle._not_to_be_stopped(later=True):
            signal.raise_signal(signal.SIGTERM)
            signal.raise_signal(signal.SIGINT)

    def test_a_disk_without_fsync_is_written_to(self):
        for number in (errno.EINVAL, errno.ENOTSUP):
            self.manifest.write_text("old")
            with mock.patch.object(os, "fsync", side_effect=OSError(number, "")):
                cargo_rattle.write_plain(self.manifest, "new")
            self.assertEqual(self.manifest.read_text(), "new")

    @unittest.skipUnless(os.name == "posix", "modes")
    def test_the_file_beside_it_is_for_your_eyes_only(self):
        modes = []
        with mock.patch.object(os, "fsync", lambda number: modes.append(stat.S_IMODE(os.fstat(number).st_mode))):
            cargo_rattle.write_plain(self.manifest, "new")
        self.assertEqual(modes, [0o600])

    def test_a_file_that_another_program_makes_meanwhile_is_not_removed(self):
        def open_fails(path, data):
            path.write_text("theirs")
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        self.manifest.unlink()
        with mock.patch.object(Path, "write_bytes", open_fails), said() as err:
            for _ in range(2):  # the second time it is there from the start
                with self.assertRaises(PermissionError):
                    cargo_rattle.write_plain(self.manifest, "new")
        self.assertEqual((self.manifest.read_text(), err.getvalue()), ("theirs", ""))

    def test_a_signal_waits_until_the_text_is_whole(self):
        """Also one that comes while the old text goes back. Then it counts, once."""
        class Stopped(BaseException):
            pass

        def stop(*_):
            raise Stopped
        real, numbers = Path.write_bytes, [getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n)]
        for number in numbers:
            self.addCleanup(signal.signal, number, signal.signal(number, stop))
        for number in numbers:
            with cargo_rattle._not_to_be_stopped():  # where proofs/ is put back, it is not heard, as before
                signal.raise_signal(number)
            for fails in (False, True):
                calls = []

                def write(path, data):
                    calls.append(data)
                    real(path, data[:3])
                    signal.raise_signal(number)
                    if fails and len(calls) == 1:
                        raise OSError(errno.ENOSPC, "No space left on device")
                    return real(path, data)
                self.manifest.write_text("the old one")
                with mock.patch.object(Path, "write_bytes", write), self.assertRaises(Stopped):
                    cargo_rattle.write_plain(self.manifest, "new text")
                self.assertEqual(self.manifest.read_text(), "the old one" if fails else "new text")
                self.assertEqual([signal.getsignal(n) for n in numbers], [stop] * len(numbers))

    @unittest.skipUnless(os.name == "posix" and os.geteuid(), "needs permissions that hold for this user")
    def test_a_read_only_file_is_refused_and_a_read_only_folder_is_not_in_the_way(self):
        old = self.manifest.read_bytes()
        self.manifest.chmod(0o444)
        self.assertIn("permission denied", self.run_here("add", "--path", "../dep", status=1))
        self.assertEqual(self.manifest.read_bytes(), old)
        self.manifest.chmod(0o644)
        self.prog.chmod(0o555)
        self.addCleanup(self.prog.chmod, 0o755)
        self.run_here("add", "--path", "../dep")
        self.assertIn("dep", self.manifest.read_text())
        self.prog.chmod(0o755)
        self.manifest.unlink()
        self.prog.chmod(0o555)  # and a new file has no place in it
        self.assertIn("cannot write %s: permission denied" % self.manifest, self.run_here("add", "--path", "../dep", status=1))

    @unittest.skipUnless(os.name == "posix" and os.geteuid(), "needs permissions that hold for this user")
    def test_a_file_that_may_be_written_and_not_read_is_written(self):
        self.manifest.chmod(0o200)
        cargo_rattle.write_plain(self.manifest, "new")
        self.manifest.chmod(0o600)
        self.assertEqual(self.manifest.read_text(), "new")

    @unittest.skipIf(os.name == "nt", "making a link needs a privilege on Windows")
    def test_a_manifest_that_is_a_link_is_still_refused(self):
        real = self.dir / "real.json"
        self.manifest.rename(real)
        self.manifest.symlink_to(real)
        old = real.read_bytes()
        self.assertIn("is a link", self.run_here("add", "--path", "../dep", status=1))
        self.assertTrue(self.manifest.is_symlink())
        self.assertEqual(real.read_bytes(), old)

    def test_ctrl_c_at_any_line_leaves_the_old_file_or_the_new_one(self):
        """Stops the write before each of its lines, not at some time."""
        def write(stop=None):
            seen = []

            def step(frame, event, _):
                if frame.f_code.co_name != "write_plain":
                    return None
                if event == "line":
                    seen.append(frame.f_lineno)
                    if len(seen) == stop:
                        raise KeyboardInterrupt
                return step
            before = sys.gettrace()
            sys.settrace(step)
            try:
                cargo_rattle.write_plain(self.manifest, "new")
            except KeyboardInterrupt:
                pass
            finally:
                sys.settrace(before)
            return len(seen)
        steps = write()
        self.assertGreater(steps, 10)
        for stop in range(1, steps + 1):
            self.manifest.write_text("old and longer")
            write(stop)
            self.assertIn(self.manifest.read_text(), ("old and longer", "new"), stop)

    def test_ctrl_c_in_the_middle_of_a_new_file_leaves_none(self):
        def half(path, data):
            with open(path, "wb") as f:
                f.write(data[:3])
            raise KeyboardInterrupt
        self.manifest.unlink()
        with mock.patch.object(Path, "write_bytes", half), self.assertRaises(KeyboardInterrupt):
            cargo_rattle.write_plain(self.manifest, "longer than three")
        self.assertFalse(self.manifest.exists())

    def test_a_full_disk_has_words(self):
        self.assertIn("cannot write a file: there is no space left", cargo_rattle.explain_os_error(OSError(errno.ENOSPC, "")))
        for number in (errno.ENOSPC, errno.EDQUOT):
            words = cargo_rattle.explain_os_error(OSError(number, "", "from", None, "to"))
            self.assertIn("cannot write %s: there is no space left" % os.path.abspath("to"), words)
        full = OSError(errno.ENOSPC, "No space left on device")  # as `write` says it, with no name
        with mock.patch.object(os, "fsync", side_effect=full):
            said = self.run_here("add", "--path", "../dep", status=1)
        self.assertIn("cannot write %s: there is no space left" % self.manifest, said)


if __name__ == "__main__":
    unittest.main()
