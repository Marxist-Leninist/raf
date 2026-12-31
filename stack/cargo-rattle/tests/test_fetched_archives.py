# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

"""A build puts the archive of each package into `target/packages`. `tree`, `metadata`, `lock` and `vendor` find it there,
so that with no network they do what the build does.

Run: python3 -m unittest discover -s tests -v
"""

import json
import os
import socket
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from test_cargo_rattle import _cwd, cargo_rattle, run_cargo_rattle
from test_metadata import no_network, write_program
from test_vendor import make_archive


class Fetched(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.prog = self.dir / "prog"
        self.packages = self.prog / "target/packages"
        self.packages.mkdir(parents=True)
        self.archive, digest = make_archive(self.packages, "tiny", "0.1.0")
        self.entry = {"version": "0.1.0", "url": "https://files.example/tiny-0.1.0.zip", "sha256": digest}
        write_program(self.prog, {"tiny": self.entry})

    def here(self, *argv, status=0, folder=None):
        with mock.patch.object(urllib.request, "urlopen", no_network), \
                mock.patch.object(socket, "create_connection", no_network), _cwd(folder or self.prog):
            code, out, err = run_cargo_rattle(*argv)
        self.assertEqual(code, status, out + err)
        return out + err

    def tiny(self, folder=None):
        return json.loads(self.here("metadata", folder=folder))["packages"][0]

    def nowhere(self):
        """No command takes the archive that is there now."""
        self.assertEqual((self.tiny()["status"], self.tiny()["local_path"]), ("not-fetched", None))
        for command in "lock", "vendor":
            self.assertIn("tiny: its archive is not here", self.here(command, "--offline", status=1))
        self.assertFalse((self.prog / "vendor").exists())

    def test_with_no_network_each_command_finds_it(self):
        self.assertEqual((self.tiny()["status"], self.tiny()["local_path"]), ("archive", self.archive.as_posix()))
        tree = self.here("tree")
        self.assertIn("tiny v0.1.0", tree)
        self.assertNotIn("not fetched", tree)
        self.here("lock", "--offline")
        self.here("vendor", "--frozen")
        self.assertTrue((self.prog / "vendor/tiny/Rattle.json").is_file())

    def test_it_is_taken_before_a_download(self):
        self.here("lock")
        self.here("vendor")

    def test_remove_and_update_know_what_it_requires(self):
        _, digest = make_archive(self.packages, "http", "0.1.0", requires={"tiny": "0.1.0"})
        write_program(self.prog, {"tiny": self.entry, "http": {
            "version": "0.1.0", "url": "https://files.example/http-0.1.0.zip", "sha256": digest}})
        self.assertIn("tiny is required by http", self.here("remove", "tiny", status=1))
        (self.dir / "index/packages").mkdir(parents=True)
        self.here("update", "--index", str(self.dir / "index"))
        lock = json.loads((self.prog / "Rattle.lock.json").read_text())
        self.assertEqual([p["requires"] for p in lock["packages"]], [{"tiny": "0.1.0"}, {}])

    def test_a_member_of_the_workspace_has_it(self):
        root = self.dir / "Rattle.json"
        (self.dir / "first").mkdir()
        write_program(self.dir / "first", {})
        root.write_text(json.dumps({"workspace": {"members": ["first", "prog"]}}))
        self.assertEqual(self.tiny(self.dir)["status"], "archive")
        self.here("lock", "--offline", folder=self.dir)
        self.here("vendor", "--offline", folder=self.dir / "first")

    def test_one_that_is_cut_or_changed_is_not_there(self):
        body = self.archive.read_bytes()
        for other in (body + b"x", body[:len(body) // 2], b""):
            self.archive.write_bytes(other)
            self.nowhere()

    def test_none_and_an_entry_with_no_such_name(self):
        self.archive.unlink()
        self.nowhere()
        write_program(self.prog, {"tiny": {**self.entry, "version": "../../../x"}})
        self.assertEqual(self.tiny()["status"], "not-fetched")

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "Windows has no such modes, and root may read all")
    def test_a_target_that_only_another_user_may_read_is_not_there(self):
        """A build as root, in a container, can leave one."""
        for path in (self.archive, self.packages, self.prog / "target"):
            with self.subTest(path=path.name):
                mode = path.stat().st_mode
                path.chmod(0)
                try:
                    self.nowhere()
                finally:
                    path.chmod(mode)

    def test_a_build_that_puts_the_archive_away_meanwhile_changes_nothing(self):
        """Its bytes were read and checked, so the file is not read a second time."""
        read = cargo_rattle.read_regular

        def once(path, *rest, **more):
            data = read(path, *rest, **more)
            if Path(path) == self.archive:
                self.archive.unlink()
            return data

        for argv in ("metadata",), ("lock", "--offline"), ("vendor", "--offline"):
            body = self.archive.read_bytes()
            with mock.patch.object(cargo_rattle, "read_regular", once):
                out = self.here(*argv)
            self.assertFalse(self.archive.exists())
            self.assertNotIn("not-fetched", out)
            self.archive.write_bytes(body)

    def test_a_pipe_and_a_folder_in_its_place_are_not_read(self):
        self.archive.unlink()
        self.archive.mkdir()
        self.nowhere()
        if hasattr(os, "mkfifo"):
            self.archive.rmdir()
            os.mkfifo(self.archive)
            self.nowhere()

    @unittest.skipIf(os.name == "nt", "making a link needs a privilege on Windows")
    def test_no_link_is_followed(self):
        for path in (self.archive, self.packages, self.prog / "target"):
            with self.subTest(path=path.name):
                path.rename(self.dir / "away")
                path.symlink_to(self.dir / "away")
                self.nowhere()
                path.unlink()
                (self.dir / "away").rename(path)

    def test_a_folder_that_is_named_goes_first(self):
        named = self.dir / "named"
        named.mkdir()
        self.assertEqual(json.loads(self.here("metadata", "--archives", str(named)))["packages"][0]["status"], "archive")
        self.here("vendor", "--offline", "--archives", str(named))
        (named / "tiny-0.1.0.zip").write_bytes(b"another")
        self.assertEqual(json.loads(self.here("metadata", "--archives", str(named)))["packages"][0]["status"], "sha256-mismatch")
        self.assertIn("the archive has the sha256", self.here("vendor", "--archives", str(named), status=1))
        os.truncate(named / "tiny-0.1.0.zip", cargo_rattle.MOST_BYTES)
        self.assertIn("has another sha256", self.here("metadata", "--archives", str(named)))
        os.truncate(named / "tiny-0.1.0.zip", cargo_rattle.MOST_BYTES + 1)
        self.assertIn("the archive is over", self.here("metadata", "--archives", str(named)))

    def test_lock_downloads_one_and_still_has_the_one_in_the_folder_that_is_named(self):
        _, digest = make_archive(self.dir, "http", "0.1.0", requires={"tiny": "0.1.0"})
        write_program(self.prog, {"tiny": self.entry, "http": {
            "version": "0.1.0", "url": "https://files.example/http-0.1.0.zip", "sha256": digest}})
        body = self.archive.read_bytes()
        self.archive.unlink()
        with mock.patch.object(cargo_rattle, "fetch", lambda url, most: body):
            self.here("lock", "--archives", str(self.dir))
            lock = json.loads((self.prog / "Rattle.lock.json").read_text())
            self.assertEqual([p["requires"] for p in lock["packages"]], [{"tiny": "0.1.0"}, {}])
            (self.dir / "Rattle.json").write_text('{"workspace": {"members": ["prog"]}}')
            self.here("lock", "--archives", str(self.dir), folder=self.dir)
            (self.dir / "http-0.1.0.zip").write_bytes(b"another")
            self.assertIn("http: http-0.1.0.zip has another sha256", self.here("lock", "--archives", str(self.dir), status=1))

    def test_a_file_url_is_the_only_place(self):
        write_program(self.prog, {"tiny": {**self.entry, "url": (self.dir / "gone.zip").as_uri()}})
        self.assertEqual(self.tiny()["status"], "not-fetched")
        self.assertIn("is not a file", self.here("vendor", status=1))


if __name__ == "__main__":
    unittest.main()
