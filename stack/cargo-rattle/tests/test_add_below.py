# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

"""`cargo rattle add`, `remove`, `update` and `vendor` from a folder below the package, such as src/: they take the
package's own Rattle.json, the one that `build` reads. No test opens a connection.

Run: python3 -m unittest discover -s tests -v
"""

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from test_add_crate_clash import make_index, make_zip
from test_build import Base, cargo_rattle, write
from test_update import FakeIndex, entry


class AddBelow(Base):
    def setUp(self):
        super().setUp()
        self.app, self.util = self.project("app"), self.project("util")

    def add(self, folder, *argv, code=0):
        got, out, err = self.run_in(folder, "add", *argv)
        self.assertEqual(got, code, out + err)
        return out + err

    def packages(self, folder=None):
        return json.loads(((folder or self.app) / "Rattle.json").read_text(encoding="utf-8")).get("packages")

    def test_a_build_after_it_uses_the_package(self):
        write(self.app / "MODULE.bazel")  # a package can be a Bazel module too
        self.add(self.app / "src", "--path", "../../util")
        code, _, err = self.build(self.app / "src")
        self.assertEqual(code, 0, err)

    def test_a_path_needed_by_a_path_is_relative_to_the_program_too(self):
        self.project("util/leaf")
        self.add(self.util, "--path", "leaf")
        src = self.app / "src"
        self.add(src, "--path", "../../util")
        self.assertEqual(self.packages()["leaf"]["path"], "../util/leaf")
        self.assertFalse((src / "Rattle.json").exists())
        code, _, err = self.build(src)
        self.assertEqual(code, 0, err)

    def test_a_folder_a_name_and_an_archive_go_into_the_manifest_of_the_package(self):
        src = self.app / "src"
        index = FakeIndex(self.tmp / "index")
        index.add("tiny", {"0.1.0": {}})
        self.assertEqual(self.run_in(self.work, "pack", str(self.util))[0], 0)
        archive = (self.work / "util-0.1.0.zip").as_uri()
        for argv, name, key, value in (
                (("--path", "../../util"), "util", "path", "../util"),
                (("tiny", "--index", str(index.folder)), "tiny", "url", entry("tiny", "0.1.0")["url"]),
                ((archive,), "util", "url", archive)):
            with self.subTest(argv=argv):
                self.add(src, *argv)
                self.assertFalse((src / "Rattle.json").exists())
                self.assertEqual(self.packages()[name][key], value)

    def test_a_crate_that_a_package_by_path_has_too_is_warned_about(self):
        crates = {"util": {"path": "."}, "keys": {"path": "keys"}}  # `keys` is known only from the folder's manifest
        write(self.util / "Rattle.json", json.dumps({"name": "util", "version": "0.1.0", "crates": crates}))
        self.add(self.app / "src", "--path", "../../util")
        make_zip(self.work / "first.zip", "first", "0.1.0", ["keys"])
        index = make_index(self.tmp / "index", {"second": [{"vers": "0.1.0", "crates": ["keys"]}]})
        for argv in (((self.work / "first.zip").as_uri(),), ("second", "--index", str(index))):
            with self.subTest(argv=argv):
                self.assertIn("both provide the crate `keys`", self.add(self.app / "src", *argv))
                self.assertEqual(self.run_in(self.app, "remove", "first" if len(argv) == 1 else "second")[0], 0)

    def test_the_package_itself_is_refused_from_below_too(self):
        self.assertIn("is the folder of the program itself", self.add(self.app / "src", "--path", "..", code=1))
        self.assertIsNone(self.packages())

    def test_a_folder_of_a_workspace_that_is_no_member_is_sent_to_a_member(self):
        write(self.work / "Rattle.json", '{"workspace": {"members": ["app", "util"]}}')
        (self.work / "notes").mkdir()
        self.assertIn("is a workspace root: run `cargo rattle add` in a member folder",
                      self.add(self.work / "notes", "--path", "../util", code=1))
        self.assertFalse((self.work / "notes/Rattle.json").exists())

    def test_where_no_folder_above_has_one_the_file_is_made_here(self):
        for folder in (self.work / "plain", self.app / "module"):  # the second is a Bazel module in the package
            with self.subTest(folder=folder.name):
                folder.mkdir()
                if folder.parent == self.app:
                    write(folder / "MODULE.bazel")
                self.add(folder, "--path", str(self.util))
                self.assertEqual(list(self.packages(folder)), ["util"])
        self.assertIsNone(self.packages())

    def test_remove_and_update_change_the_manifest_of_the_package(self):
        src = self.app / "src"
        index = FakeIndex(self.tmp / "index")
        index.add("tiny", {"0.1.0": {}, "0.1.1": {}})
        self.add(src, "tiny@0.1.0", "--index", str(index.folder))
        code, out, err = self.run_in(src, "update", "--index", str(index.folder))
        self.assertEqual(code, 0, out + err)
        self.assertEqual(self.packages()["tiny"]["version"], "0.1.1")
        self.assertTrue((self.app / "Rattle.lock.json").is_file())
        code, out, err = self.run_in(src, "remove", "tiny")
        self.assertEqual(code, 0, out + err)
        self.assertEqual(self.packages(), {})
        self.assertEqual([p.name for p in src.iterdir()], ["main.rt"])

    def test_vendor_puts_its_folder_beside_the_manifest_unless_you_name_one(self):
        src = self.app / "src"
        self.assertEqual(self.run_in(self.work, "pack", str(self.util))[0], 0)
        self.add(src, (self.work / "util-0.1.0.zip").as_uri())
        for argv, folder, path in (((), self.app / "vendor", "vendor/util"), (("mine",), src / "mine", "src/mine/util"),
                                   (("--manifest-path", "../Rattle.json"), src / "vendor", "src/vendor/util")):  # as before
            with self.subTest(argv=argv):
                self.assertFalse(folder.exists())
                code, out, err = self.run_in(src, "vendor", *argv)
                self.assertEqual(code, 0, out + err)
                self.assertTrue((folder / "util/Rattle.json").is_file())
                self.assertEqual(json.loads(out)["packages"]["util"]["path"], path)
                self.assertIn("in place of the one in %s," % Path("../Rattle.json"), err)
        self.assertIn("in place of the one in Rattle.json,", self.run_in(self.app, "vendor")[2])

    def test_a_package_on_another_drive_is_named_by_its_whole_path(self):
        index = FakeIndex(self.tmp / "index")
        index.add("tiny", {"0.1.0": {}})
        self.add(self.app, "--path", "../util")
        relpath = os.path.relpath

        def of_windows(path, start=None):
            if start is None:  # from the current folder, which is on the other drive
                raise ValueError("path is on mount 'C:', start on mount 'X:'")
            return relpath(path, start)

        with mock.patch.object(cargo_rattle, "_same_drive", return_value=False), \
                mock.patch.object(os.path, "relpath", of_windows):
            code, out, err = self.run_in(self.app / "src", "update", "--index", str(index.folder))
            self.assertEqual(code, 0, out + err)
            code, out, err = self.run_in(self.app / "src", "vendor")
            self.assertEqual(code, 0, out + err)
        self.assertIn("in place of the one in %s," % (self.app / "Rattle.json"), err)

    def test_a_module_with_no_list_of_its_own_is_not_the_package_above_it(self):
        module = self.app / "module"
        write(module / "MODULE.bazel")
        self.add(self.app, "--path", "../util")
        for argv in (("remove", "util"), ("update",), ("vendor",)):
            with self.subTest(argv=argv):
                code, _, err = self.run_in(module, *argv)
                self.assertEqual(code, 1)
                self.assertIn(str(module), err)
        self.assertEqual(list(self.packages()), ["util"])


if __name__ == "__main__":
    unittest.main()
