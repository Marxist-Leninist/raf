# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for a key that is twice in one object of Rattle.json: each command that writes the file again stops and
names the key, as only the last of the two was read. Nothing is written, in no file.

Run: python3 -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_cargo_rattle import _cwd, cargo_rattle, run_cargo_rattle
from test_update import FakeIndex, entry
from test_vendor import make_archive


class DoubleKeyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.prog = self.dir / "prog"
        self.index = FakeIndex(self.dir / "index")
        for name in ("one", "two", "new"):
            self.index.add(name, {"0.1.0": {}, "0.1.1": {}})
        self.one, self.two = ('"%s": %s' % (n, json.dumps(entry(n, "0.1.0"))) for n in ("one", "two"))
        self.twice = '{"packages": {%s}, "packages": {%s}}' % (self.one, self.two)

    def write(self, file, text):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
        return file

    def tree(self):
        return {str(p): p.read_bytes() for p in self.dir.rglob("*") if p.is_file()}

    def run_in(self, folder, *argv):
        with _cwd(folder):
            return run_cargo_rattle(*argv)

    def refused(self, *argv, key="packages", folder=None, file=None):
        before = self.tree()
        code, out, err = self.run_in(folder or self.prog, *argv)
        self.assertEqual(code, 1, out + err)
        self.assertIn('the key "%s" is there twice in %s: write each key once' % (key, file or self.prog / "Rattle.json"), err)
        self.assertEqual(out, "")
        self.assertEqual(self.tree(), before)

    def update(self, *argv):
        return ("update", "--index", str(self.index.folder)) + argv

    def test_every_way_to_write_the_file_stops(self):
        self.write(self.prog / "Rattle.json", self.twice)
        self.write(self.dir / "low/Rattle.json", '{"name": "low", "version": "0.1.0", "crates": {"low": {"path": "."}}}')
        archive, _ = make_archive(self.dir, "new", "0.1.0")
        data = Path(archive).read_bytes()
        for argv in (("add", "new", "--index", str(self.index.folder)), ("add", "--path", str(self.dir / "low")),
                     ("add", "https://example.com/new-0.1.0.zip"), ("remove", "two"), ("remove", "two", "--dry-run"),
                     self.update(), self.update("two"), self.update("--dry-run")):
            with self.subTest(argv), mock.patch.object(cargo_rattle, "fetch", lambda *a, **k: data):
                self.refused(*argv)

    def test_a_name_that_only_the_first_of_the_two_has_is_not_called_absent(self):
        self.write(self.prog / "Rattle.json", self.twice)
        self.refused("remove", "one")
        self.refused(*self.update("one"))

    def test_a_key_deep_in_an_entry_or_in_an_object_that_nobody_reads_stops_it_too(self):
        for key, text in (("version", '{"packages": {%s}}' % self.two.replace('"version"', '"version": "0.0.1", "version"')),
                          ("a", '{"mine": [{"a": 1, "a": 2}], "packages": {%s}}' % self.two)):
            with self.subTest(key):
                self.write(self.prog / "Rattle.json", text)
                self.refused("remove", "two", key=key)
                self.refused(*self.update(), key=key)

    def test_the_encodings_that_add_path_reads_are_looked_through_too(self):
        text = '{"mine": {"a": 1, "a": 2}, "packages": {}}'
        self.write(self.dir / "low/Rattle.json", '{"name": "low", "version": "0.1.0", "crates": {"low": {"path": "."}}}')
        self.prog.mkdir()
        lost = text.replace("1", '"\ud800"').encode("utf-8", "surrogatepass")  # half of a pair, in the value that is not read
        for data in (text.encode("utf-16"), text.encode("utf-16-le"), text.encode("utf-32"), text.encode("utf-8-sig"), lost):
            with self.subTest(data[:8]):
                (self.prog / "Rattle.json").write_bytes(data)
                self.refused("add", "--path", str(self.dir / "low"), key="a")
        (self.prog / "Rattle.json").write_bytes('{"mine": {"a": 1}}'.encode("utf-16"))
        code, out, err = self.run_in(self.prog, "add", "--path", str(self.dir / "low"))
        self.assertEqual(code, 0, out + err)
        data = json.loads((self.prog / "Rattle.json").read_text(encoding="utf-8"))
        self.assertEqual(data, {"mine": {"a": 1}, "packages": {"low": {"version": "0.1.0", "path": "../low"}}})

    def workspace(self, second):
        """A workspace of the members `a`, which is right, and `b` with the text SECOND."""
        self.write(self.prog / "Rattle.json", '{"workspace": {"members": ["a", "b"]}}')
        member = '{"name": "%s", "version": "0.1.0", "crates": {"%s": {"path": "."}}, %s}'
        self.write(self.prog / "a/Rattle.json", member % ("a", "a", '"packages": {%s}' % self.two))
        return self.write(self.prog / "b/Rattle.json", member % ("b", "b", second))

    def test_update_writes_no_member_when_the_last_one_has_a_key_twice(self):
        file = self.workspace('"packages": {%s}, "packages": {%s}' % (self.one, self.two))
        self.refused(*self.update(), file=file)
        self.refused(*self.update("one"), file=file)
        self.refused("remove", "-p", "b", "two", file=file)

    def test_a_member_that_is_not_written_does_not_stop_it(self):
        self.workspace('"mine": 1, "mine": 2, "packages": {%s}' % self.one)
        code, out, err = self.run_in(self.prog, *self.update("two"))
        self.assertEqual(code, 0, out + err)
        data = json.loads((self.prog / "a/Rattle.json").read_text(encoding="utf-8"))
        self.assertEqual(data["packages"]["two"]["version"], "0.1.1")

    def test_a_file_with_each_key_once_is_written_as_before(self):
        self.write(self.prog / "Rattle.json", '{"packages": {%s, %s}}' % (self.one, self.two))
        self.assertEqual(self.run_in(self.prog, *self.update())[0], 0)
        self.assertEqual(self.run_in(self.prog, "remove", "two")[0], 0)
        data = json.loads((self.prog / "Rattle.json").read_text(encoding="utf-8"))
        self.assertEqual(data, {"packages": {"one": entry("one", "0.1.1")}})


if __name__ == "__main__":
    unittest.main()
