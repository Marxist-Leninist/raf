# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

"""A command that changes the packages of a Rattle.json leaves the letters of the other lines as they are.

Run: python3 -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_cargo_rattle import _cwd, cargo_rattle, run_cargo_rattle
from test_vendor import make_archive


class Letters(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.manifest = self.dir / "prog/Rattle.json"
        self.manifest.parent.mkdir()
        (self.dir / "dep").mkdir()
        (self.dir / "dep/Rattle.json").write_text(json.dumps(
            {"name": "dep", "version": "0.1.0", "crates": {"dep": {"path": "."}}}))

    def there_and_back(self, words, start=""):
        """Adds a package to a manifest with WORDS, a JSON text, removes it again, and gives the bytes before, between
        and after."""
        self.manifest.write_text(start + '{\n  "description": %s,\n  "packages": {}\n}\n' % words, encoding="utf-8", newline="\n")
        seen = [self.manifest.read_bytes()]
        for command in (("add", "--path", "../dep"), ("remove", "dep")):
            with _cwd(self.manifest.parent):
                code, _, err = run_cargo_rattle(*command)
            self.assertEqual(code, 0, err)
            seen.append(self.manifest.read_bytes())
        return seen

    def test_a_letter_stays_a_letter_and_an_escape_an_escape(self):
        for words in ('"Caf\u00e9 \\u061c \\u200e \\u200f \\u2066 \\u2069"', '"Caf\u00e9 \U0001f980"', '"Caf\\u00e9"', '"Caf\u00e9 \\u202e \\u2028 \\u009b"', '"plain"'):
            before, between, after = self.there_and_back(words)
            self.assertIn(words.encode(), between)
            self.assertEqual(after, before)

    def test_a_byte_order_mark_is_no_letter(self):
        for words in ('"Caf\\u00e9"', '"Caf\u00e9"'):
            _, between, after = self.there_and_back(words, "\ufeff")
            for text in between, after:
                self.assertIn(words.encode(), text)
                self.assertTrue(text.startswith(b"{"))  # a file that `cargo rattle` writes has no mark

    def test_add_of_an_archive_keeps_them_too(self):
        archive, _ = make_archive(self.dir, "tiny", "0.1.0")
        self.manifest.write_text('{"description": "Caf\u00e9"}\n', encoding="utf-8")
        with _cwd(self.manifest.parent):
            code, _, err = run_cargo_rattle("add", archive.as_uri())
        self.assertEqual(code, 0, err)
        self.assertIn('"description": "Caf\u00e9"'.encode(), self.manifest.read_bytes())

    def test_add_by_name_and_update_keep_them_too(self):
        data = {"description": "Caf\u00e9", "packages": {}}
        self.manifest.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        with _cwd(self.manifest.parent):
            cargo_rattle.write_program_entry("dep", {"version": "0.1.0", "path": "../dep"})
        self.assertIn('"description": "Caf\u00e9"'.encode(), self.manifest.read_bytes())
        plan = [(self.manifest, data)], {"packages": []}, []
        with _cwd(self.manifest.parent), mock.patch.object(cargo_rattle, "plan_update", return_value=plan):
            code, _, err = run_cargo_rattle("update")
        self.assertEqual(code, 0, err)
        self.assertEqual(self.manifest.read_bytes(),
                         '{\n  "description": "Caf\u00e9",\n  "packages": {}\n}\n'.encode())

    def test_what_no_file_can_hold_is_an_escape(self):
        self.manifest.write_text('"\u00e9"', encoding="utf-8")
        text = cargo_rattle.manifest_text({"name": "\u00e9 \ud800"}, self.manifest)
        self.assertEqual(text.encode("utf-8"), '{\n  "name": "\u00e9 \\ud800"\n}\n'.encode())

    def test_a_manifest_over_the_limit_is_not_read_whole(self):
        self.manifest.write_text('"plain, and longer than ten bytes"')
        with mock.patch.object(cargo_rattle, "MOST_MANIFEST", 10):
            self.assertIn("\u00e9", cargo_rattle.manifest_text("\u00e9", self.manifest))


if __name__ == "__main__":
    unittest.main()
