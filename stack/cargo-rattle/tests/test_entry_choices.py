# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

"""An entry of `packages` can say `optional`, `features` and `default_features`. Each command that writes a new version or
another place into the entry leaves those as they are.

Run: python3 -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from test_cargo_rattle import _cwd, run_cargo_rattle
from test_update import FakeIndex, entry
from test_vendor import make_archive

CHOICES = {"optional": True, "features": ["fast"], "default_features": False}


class EntryChoices(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.index = FakeIndex(self.dir / "index")
        self.index.add("tiny", {"0.1.0": {}, "0.1.1": {}})
        self.archive, self.digest = make_archive(self.dir, "tiny", "0.1.1")
        self.folder = self.dir / "tiny"
        self.folder.mkdir()
        (self.folder / "Rattle.json").write_text('{"name": "tiny", "version": "0.1.1", "crates": {"tiny": {"path": "."}}}')
        self.prog = self.dir / "prog"
        self.prog.mkdir()

    def written(self, old, *argv, folder=None):
        """(the entry of tiny after the command, what it said)."""
        file = (folder or self.prog) / "Rattle.json"
        file.write_text(json.dumps({"packages": {} if old is None else {"tiny": old}}))
        with _cwd(folder or self.prog):
            code, out, err = run_cargo_rattle(*argv)
        self.assertEqual(code, 0, out + err)
        return json.loads(file.read_text())["packages"]["tiny"], out + err

    def test_each_command_leaves_them_as_they_are(self):
        index, url = ("--index", str(self.index.folder)), self.archive.as_uri()
        for argv, new in ((("add", "tiny", *index), entry("tiny", "0.1.1")),
                          (("add", "tiny@0.1.1", *index), entry("tiny", "0.1.1")),
                          (("add", url), {"version": "0.1.1", "url": url, "sha256": self.digest}),
                          (("add", "--path", "../tiny"), {"version": "0.1.1", "path": "../tiny"}),
                          (("update", *index), entry("tiny", "0.1.1"))):
            for choices in (CHOICES, {}, *({key: value} for key, value in CHOICES.items())):
                with self.subTest(argv=argv, choices=choices):
                    self.assertEqual(self.written({**entry("tiny", "0.1.0"), **choices}, *argv)[0], {**new, **choices})
            if argv[0] == "add":  # and there is nothing to keep in the first entry, or in one that is no object
                self.assertEqual(self.written(None, *argv)[0], new)
                self.assertEqual(self.written("0.1.0", *argv)[0], new)
                self.assertEqual(self.written(["features"], *argv)[0], new)

    def test_the_place_that_the_entry_had_does_not_stay(self):
        old = {"version": "0.1.0", "path": "../old", **CHOICES}
        self.assertEqual(self.written(old, "add", "tiny", "--index", str(self.index.folder))[0], {**entry("tiny", "0.1.1"), **CHOICES})

    def test_the_same_entry_again_replaces_nothing(self):
        said = self.written({**entry("tiny", "0.1.1"), **CHOICES}, "add", "tiny", "--index", str(self.index.folder))[1]
        self.assertNotIn("it replaces", said)
        self.assertIn("it replaces tiny 0.1.0",
                      self.written({**entry("tiny", "0.1.0"), **CHOICES}, "add", "tiny", "--index", str(self.index.folder))[1])

    def test_the_same_bytes_from_another_place_are_no_other_sha256(self):
        for old, warned in (({"url": "https://example.org/tiny.zip"}, False), ({"sha256": "0" * 64}, True), (entry("tiny", "0.1.0"), False)):
            said = self.written({**entry("tiny", "0.1.1"), **old}, "add", "tiny", "--index", str(self.index.folder))[1]
            self.assertIn("it replaces tiny", said)
            self.assertEqual("another sha256" in said, warned, said)
        said = self.written({"version": "0.1.1", "path": "../tiny"}, "add", "tiny", "--index", str(self.index.folder))[1]
        self.assertIn("it replaces tiny 0.1.1 (../tiny)", said)
        self.assertNotIn("another sha256", said)

    def test_members_that_differ_in_a_choice_are_told_which(self):
        (self.dir / "Rattle.json").write_text('{"workspace": {"members": ["other", "prog"]}}')
        other = self.dir / "other"
        other.mkdir()
        (other / "Rattle.json").write_text(json.dumps({"packages": {"tiny": entry("tiny", "0.1.1")}}))
        for old, word in (({"features": ["fast"]}, "`features`"), ({"optional": True, "features": ["fast"]}, "`features`, `optional`")):
            self.written({**entry("tiny", "0.1.0"), **old}, "add", "tiny", "--index", str(self.index.folder))
            with _cwd(self.prog):
                code, out, err = run_cargo_rattle("lock")
            self.assertEqual(code, 1, out + err)
            self.assertIn("but with another %s\n" % word, err)
        # Also if the first member has the key, and `null` is not the same as no key.
        for here, there, word in (({}, {"features": ["fast"]}, "`features`"), ({"features": None}, {}, "`features`"),
                                  ({"features": []}, {}, "`features`"), ({"a\x1b[31m": 1}, {}, "`a\ufffd[31m`")):
            for folder, choices in ((self.prog, here), (other, there)):
                (folder / "Rattle.json").write_text(json.dumps({"packages": {"tiny": {**entry("tiny", "0.1.1"), **choices}}}))
            with _cwd(self.prog):
                self.assertIn("but with another %s\n" % word, run_cargo_rattle("lock")[2])
        (other / "Rattle.json").write_text(json.dumps({"packages": {"tiny": entry("tiny", "0.1.1")}}))
        self.written(entry("tiny", "0.1.0"), "add", "tiny@0.1.0", "--index", str(self.index.folder))
        with _cwd(self.prog):
            err = run_cargo_rattle("lock")[2]
        self.assertIn("other has 0.1.1 from", err)
        self.assertNotIn("but with another", err)  # the version says it already

    def test_update_does_it_for_a_member_of_a_workspace(self):
        (self.dir / "Rattle.json").write_text('{"workspace": {"members": ["prog"]}}')
        self.assertEqual(self.written({**entry("tiny", "0.1.0"), **CHOICES}, "update", "--index", str(self.index.folder))[0],
                         {**entry("tiny", "0.1.1"), **CHOICES})

    def test_vendor_prints_them_in_the_entry_that_takes_the_place(self):
        listed = {"tiny": {"version": "0.1.1", "url": self.archive.as_uri(), "sha256": self.digest, **CHOICES}}
        (self.prog / "Rattle.json").write_text(json.dumps({"packages": listed}))
        with _cwd(self.prog):
            code, out, err = run_cargo_rattle("vendor")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out), {"packages": {"tiny": {"version": "0.1.1", "path": "vendor/tiny", **CHOICES}}})


if __name__ == "__main__":
    unittest.main()
