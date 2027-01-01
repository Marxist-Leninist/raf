# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

"""What may not be read is named as that, and doesn't go missing from an archive; a read-only disk is named too.

Run: python3 -m unittest discover -s tests -v
"""

import errno
import os
import subprocess
import sys
import unittest
from unittest import mock

import test_prove
from test_build import Base, cargo_rattle, write
from test_cargo_rattle import SCRIPT


class DiskErrors(Base):
    def test_a_read_only_disk_is_named_and_what_to_do(self):
        path = os.path.join(os.path.abspath(os.sep), "foo")
        words = cargo_rattle.explain_os_error(OSError(errno.EROFS, "Read-only file system", path))
        self.assertIn("cannot write %s: that disk is read-only" % path, words)
        self.assertIn("--target-dir", words)


class Packing(Base):
    def setUp(self):
        super().setUp()
        self.folder = self.project("parser")
        write(self.folder / "src/deep/a.rt", "// a\n")
        write(self.folder / "build/a.txt", "a")  # a folder of this name is packed
        write(self.folder / "target/x/a", "a")
        write(self.folder / "src/target/a.rt", "// a\n")  # not the one of a build
        write(self.folder / ".git/x/a", "a")

    def pack(self, shut=None, mode=0):
        """The status and the messages of `pack` with SHUT, a path in the package, in MODE."""
        archive = self.work / "parser-0.1.0.zip"
        path = self.folder / shut if shut else None
        if path:
            before = path.stat().st_mode & 0o777
            path.chmod(mode)
        try:
            done = subprocess.run([sys.executable, str(SCRIPT), "pack", str(self.folder)], cwd=self.work,
                                  capture_output=True, text=True)
        finally:
            if path:
                path.chmod(before)
        self.assertEqual(archive.exists(), done.returncode == 0)
        return done.returncode, done.stderr


@unittest.skipUnless(os.name == "posix" and os.geteuid(), "needs permissions that hold for this user")
class Unreadable(Packing):
    def test_pack_stops_at_what_it_may_not_read_and_names_it(self):
        for shut, mode in (("src/deep", 0), ("src/deep", 0o444), ("build", 0), ("src/target", 0),
                           (".", 0), (".", 0o311), (".", 0o444), ("src/deep/a.rt", 0)):
            with self.subTest(shut=shut, mode=oct(mode)):
                status, err = self.pack(shut, mode)
                self.assertEqual(status, 1, err)
                self.assertIn("cannot read %s: permission denied" % os.path.abspath(self.folder / shut), err)

    def test_an_earlier_archive_stays_when_a_file_may_not_be_read(self):
        self.assertEqual(self.pack()[0], 0)
        archive = self.work / "parser-0.1.0.zip"
        before = archive.read_bytes()
        shut = self.folder / "src/deep/a.rt"
        shut.chmod(0)
        self.addCleanup(shut.chmod, 0o644)
        self.assertEqual(self.run_in(self.work, "pack", str(self.folder))[0], 1)
        self.assertEqual(archive.read_bytes(), before)

    def test_a_folder_that_is_not_packed_stops_nothing(self):
        for shut in ("target", "target/x", ".git", ".git/x"):
            with self.subTest(shut=shut):
                status, err = self.pack(shut)
                self.assertEqual(status, 0, err)
                (self.work / "parser-0.1.0.zip").unlink()
        os.symlink("../target/x", self.folder / "src/link")  # nor what a link to a folder leads to
        self.assertEqual(self.pack("target/x")[0], 0)

    def test_a_folder_that_may_be_read_and_not_written_is_still_said_to_be_that(self):
        shut = self.folder / "src/deep"
        shut.chmod(0o555)
        self.addCleanup(shut.chmod, 0o755)
        plain = write(self.folder / "plain", "")
        plain.chmod(0o444)
        for path in (shut, plain, shut / "new"):
            words = cargo_rattle.explain_os_error(PermissionError(errno.EACCES, "Permission denied", str(path)))
            self.assertIn("cannot write %s: permission denied" % path, words)

    def test_a_file_that_may_be_neither_is_not_said_to_be_one_or_the_other(self):
        self.assertEqual(self.pack()[0], 0)
        (self.work / "parser-0.1.0.zip").chmod(0)
        status, _, err = self.run_in(self.work, "pack", str(self.folder))
        self.assertEqual(status, 1)
        self.assertIn("cannot open %s: permission denied" % os.path.abspath(self.work / "parser-0.1.0.zip"), err)
        shut = self.folder / "src/deep"
        shut.chmod(0o444)  # its names can be read, and nothing in it
        self.addCleanup(shut.chmod, 0o755)
        words = cargo_rattle.explain_os_error(PermissionError(errno.EACCES, "Permission denied", str(shut)))
        self.assertIn("cannot open %s: permission denied" % shut, words)

    def test_a_folder_that_refuses_whatever_its_mode_says_is_named(self):
        """A Mac's privacy settings and Windows's lists of access do that."""
        shut, scan = str(self.folder / "src/deep"), os.scandir

        def refuses(path="."):
            if os.path.abspath(os.fspath(path)) == os.path.abspath(shut):
                raise PermissionError(errno.EACCES, "Permission denied", shut)
            return scan(path)
        with mock.patch.object(os, "scandir", refuses):
            status, _, err = self.run_in(self.work, "pack", str(self.folder))
        self.assertEqual(status, 1, err)
        self.assertIn("cannot read %s: permission denied" % os.path.abspath(shut), err)


class DiskErrorsInAPackage(Packing):
    @unittest.skipUnless(os.name == "posix", "makes a link")
    def test_a_disk_error_in_a_folder_stops_pack_and_an_earlier_archive_stays(self):
        self.assertEqual(self.pack()[0], 0)
        archive = self.work / "parser-0.1.0.zip"
        archive.write_bytes(b"earlier")
        os.symlink("../build", self.folder / "src/link")
        for bad, seen, times in ((".", ".", 1), ("src/deep", "src/deep", 1), ("src/deep", "src/deep", 9),
                                 ("src/link", "src/link", 1), ("target/x", None, 9), (".git", None, 9)):
            self.fails_to_list(archive, bad, seen, times, errno.EIO, "Input/output error")
            if bad != "target/x" and bad != ".git":  # refused once, and open again when `pack` looks a second time
                self.fails_to_list(archive, bad, seen, times, errno.EACCES, "permission denied. Change its permissions")
        for bad in (".", "src/deep"):  # the disk is gone by now: nothing says that this is a folder
            self.fails_to_list(archive, bad, bad, 9, errno.EIO, "Input/output error", gone=True)

    def fails_to_list(self, archive, bad, seen, times, number, says, gone=False):
        """`pack` when the first TIMES that BAD is listed fail with NUMBER: it names SEEN, or None if it packs. When BAD is
        GONE, `isdir` says False from then on."""
        real, isdir, left = os.listdir, os.path.isdir, [times]
        kind = PermissionError if number == errno.EACCES else OSError

        def failing(path="."):
            if left[0] and os.path.abspath(os.fspath(path)) == os.path.abspath(self.folder / bad):
                left[0] -= 1
                raise kind(number, "Input/output error", os.fspath(path))
            return real(path)

        def is_folder(path):
            lost = gone and left[0] < times and os.path.abspath(path) == os.path.abspath(self.folder / bad)
            return not lost and isdir(path)
        # `iterdir` asks `listdir` or `scandir`, by the version of Python: here it asks `listdir`
        with self.subTest(bad=bad, times=times, number=number, gone=gone), mock.patch.object(os, "listdir", failing), \
                mock.patch.object(os.path, "isdir", is_folder), \
                mock.patch.object(cargo_rattle.Path, "iterdir",
                                  lambda path: [path / name for name in os.listdir(path)]):
            status, _, err = self.run_in(self.work, "pack", str(self.folder))
            self.assertLess(left[0], times)
            if seen:
                self.assertEqual(status, 1, err)
                self.assertIn("cannot read %s: %s" % (os.path.abspath(self.folder / seen), says), err)
                self.assertEqual(archive.read_bytes(), b"earlier")
            else:  # nothing in there is packed
                self.assertEqual(status, 0, err)
                archive.write_bytes(b"earlier")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "makes a pipe")
    def test_a_pipe_is_named_as_no_plain_file_and_not_as_a_folder_that_fails(self):
        os.mkfifo(self.folder / "src/pipe")
        status, err = self.pack()
        self.assertEqual(status, 1, err)
        self.assertIn("pipe is not a plain file", err)

    def test_a_disk_that_fails_at_any_listing_of_the_package_folder_gives_no_archive(self):
        shut, archive = os.path.abspath(self.folder), self.work / "parser-0.1.0.zip"
        for when in (1, 2, 3):  # `pack` lists its folder three times
            archive.unlink(missing_ok=True)
            isdir, listdir, scandir, listed = os.path.isdir, os.listdir, os.scandir, []

            def listing(real, path):
                if os.path.abspath(os.fspath(path)) == shut:
                    listed.append(path)
                    if len(listed) >= when:
                        raise OSError(errno.EIO, "Input/output error", shut)
                return real(path)

            def is_folder(path):  # from the failure on, the disk does not even say that it is a folder
                return not (len(listed) >= when and os.path.abspath(os.fspath(path)) == shut) and isdir(path)
            with self.subTest(when=when), mock.patch.object(os.path, "isdir", is_folder), \
                    mock.patch.object(os, "listdir", lambda path=".": listing(listdir, path)), \
                    mock.patch.object(os, "scandir", lambda path=".": listing(scandir, path)), \
                    mock.patch.object(cargo_rattle.Path, "iterdir",
                                      lambda path: [path / name for name in os.listdir(path)]):
                status, _, err = self.run_in(self.work, "pack", str(self.folder))
                self.assertGreaterEqual(len(listed), when)
                self.assertEqual(status, 1, err)
                self.assertIn("cannot read %s: Input/output error" % shut, err)
                self.assertFalse(archive.exists())

    def test_a_manifest_that_the_disk_cannot_answer_for_is_not_made_up_from_rattle_toml(self):
        write(self.folder / "rattle.toml", '[package]\nname = "parser"\n')
        bad, stat = os.path.abspath(self.folder / "Rattle.json"), os.stat

        def fails(path, *args, **kwargs):
            if not isinstance(path, int) and os.path.abspath(os.fspath(path)) == bad:
                raise OSError(errno.EIO, "Input/output error", bad)
            return stat(path, *args, **kwargs)
        with mock.patch.object(os, "stat", fails):
            status, _, err = self.run_in(self.work, "pack", str(self.folder))
        self.assertEqual(status, 1, err)
        self.assertIn("cannot read %s: Input/output error" % bad, err)
        self.assertFalse((self.work / "parser-0.1.0.zip").exists())

    def test_only_folders_are_listed(self):
        write(self.folder / "one/a.rt", "// a\n")
        write(self.folder / "one/two/b.rt", "// b\n")
        errors = {}
        found = cargo_rattle._paths_below(self.folder / "one", errors)
        self.assertEqual(sorted(p.relative_to(self.folder).as_posix() for p in found),
                         ["one/a.rt", "one/two", "one/two/b.rt"])
        self.assertEqual(errors, {})  # a build leaves many files in `target`, and each would be an error here

    def test_a_disk_error_in_the_folder_itself_is_named(self):
        shut, scan = os.path.abspath(self.folder), os.scandir

        def fails(path="."):
            if os.path.abspath(os.fspath(path)) == shut:
                raise OSError(errno.EIO, "Input/output error", shut)
            return scan(path)
        with mock.patch.object(os, "scandir", fails):
            status, _, err = self.run_in(self.work, "pack", str(self.folder))
        self.assertEqual(status, 1, err)
        self.assertIn("cannot read %s: Input/output error" % shut, err)


class DiskErrorsInAProof(test_prove.ProveBase):
    def crate(self):
        files = {"specs/Lib.antt": "-- s\n", "proofs/Lib.antt": "-- p\n"}
        return self.package(self.work / "p", {"sift": ("lib", ["std"], files)})

    def refused(self, pkg, name, bad):
        """`prove` when `os.NAME` of BAD fails: it names BAD and starts no step."""
        real = getattr(os, name)

        def fails(path=".", *args, **kwargs):
            if kwargs.get("follow_symlinks", True) and not isinstance(path, int) and os.path.abspath(os.fspath(path)) == bad:
                raise OSError(errno.EIO, "Input/output error", bad)
            return real(path, *args, **kwargs)
        with mock.patch.object(os, name, fails):
            status, _, err = self.prove(pkg)
        self.assertEqual(status, 1, err)
        self.assertIn("cannot read %s: Input/output error" % bad, err)
        self.assertEqual(self.exec.calls, [])

    def test_a_folder_of_a_crate_that_cannot_be_listed_stops_prove(self):
        pkg = self.crate()
        self.refused(pkg, "scandir", os.path.abspath(pkg / "crates/sift/proofs"))

    def test_a_folder_of_a_crate_that_the_disk_cannot_answer_for_stops_prove(self):
        pkg = self.crate()
        self.refused(pkg, "stat", os.path.abspath(pkg / "crates/sift/specs"))


if __name__ == "__main__":
    unittest.main()
