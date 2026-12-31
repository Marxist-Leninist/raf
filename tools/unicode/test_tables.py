#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests of tables.py, without a rustc: `python3 tools/unicode/test_tables.py`."""
import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import tables  # noqa: E402


def committed():
    """The arrays of the two files, and the text of each."""
    texts = {name: (tables.FOLDER / name).read_text(encoding="utf-8") for name in tables.FILES}
    found = {}
    for text in texts.values():
        for it in tables.ARRAY.finditer(text):
            found[it[2]] = [int(number, 0) for number in it[5].replace("\n", " ").split(",") if number.strip()]
        for it in tables.LONG.finditer(text):
            words = it[3].replace("\\\n", " ").split()
            found[it[2]] = [[int(code, 16) for code in re.findall(r"\\u\{(\w+)\}", word)] for word in words]
    return texts, found


def properties(found):
    """What the lookup in properties.rt gives for each code."""
    result = []
    for start in range(0, tables.CODES, 8):
        page = found["PAGE_OF"][start // 4096]
        row = found["ROW_OF"][page * 32 + start // 128 % 32]
        cell = found["CELL_OF"][row * 8 + start // 16 % 8]
        result += found["CELLS"][cell * 2 + start // 8 % 2].to_bytes(8, "little")
    return result


def cases(found, name):
    result = {}
    for run, target in zip(found[f"{name}_RUNS"], found[f"{name}_TARGETS"]):
        first = run >> 8
        for offset in range(0, (run & 0x7F) + 1, 2 if run & 0x80 else 1):
            result[first + offset] = [target + offset]
    return result


class Tables(unittest.TestCase):
    def test_the_committed_tables_come_out_again(self):
        texts, found = committed()
        uppercase = cases(found, "UPPERCASE")
        uppercase.update({word[0]: word[1:] for word in found["LONG_UPPERCASE"]})
        new = tables.arrays(properties(found), cases(found, "LOWERCASE"), uppercase)
        self.assertEqual(new, found)
        for name, text in texts.items():
            version = tables.VERSION.search(text)[0].split()[-1]
            self.assertEqual(tables.written(text, version, new), text, name)

    def test_blocks_that_are_alike_are_kept_once(self):
        self.assertEqual(tables.blocks([1, 2, 3, 4, 1, 2], 2), ([0, 1, 0], [1, 2, 3, 4]))

    def test_a_run_has_every_code_or_every_other_one(self):
        self.assertEqual(tables.runs({10: [20], 11: [21], 12: [22]}), ([10 << 8 | 2], [20]))
        self.assertEqual(tables.runs({10: [11], 12: [13], 14: [15]}), ([10 << 8 | 0x80 | 4], [11]))

    def test_a_run_passes_over_no_code_that_has_another_case(self):
        starts, targets = tables.runs({10: [11], 11: [50], 12: [13]})
        self.assertEqual((starts, targets), ([10 << 8, 11 << 8, 12 << 8], [11, 50, 13]))

    def test_a_run_is_no_longer_than_its_byte_can_say(self):
        starts, _ = tables.runs({code: [code + 1000] for code in range(200)})
        self.assertEqual(starts, [0x7F, 0x80 << 8 | 199 - 0x80])

    def test_a_code_with_no_other_case_or_a_longer_one_is_in_no_run(self):
        self.assertEqual(tables.runs({10: [10], 11: [1, 2]}), ([], []))

    def test_an_array_that_no_declaration_is_found_for_is_refused(self):
        texts = {"properties.rt": "Generated data of Unicode 1.0.0\nconst ROW_OF: &[u16;1] = &[\n    0,\n];"}
        with self.assertRaisesRegex(ValueError, "ROW_OF"):
            tables.changes(texts, "1.0.0", {"ROW_OF": [1]})

    def test_a_file_without_its_version_is_refused(self):
        texts = {"properties.rt": "Unicode 1.0\nconst ROW_OF: &[u16; 1] = &[\n    1,\n];"}
        with self.assertRaisesRegex(ValueError, "which version"):
            tables.changes(texts, "1.0.0", {"ROW_OF": [1]})

    def test_the_files_that_would_change_come_back(self):
        texts = {"properties.rt": "Generated data of Unicode 1.0.0\nconst ROW_OF: &[u16; 1] = &[\n    1,\n];"}
        self.assertEqual(tables.changes(texts, "1.0.0", {"ROW_OF": [1]}), {})
        self.assertIn("    2,", tables.changes(texts, "1.0.0", {"ROW_OF": [2]})["properties.rt"])

    def test_a_longer_lowercase_that_the_library_lacks_is_refused(self):
        tables.by_hand({0x130: [0x69, 0x307], 0x41: [0x61]})
        for lowercase in ({}, {0x130: [0x69]}, {0x130: [0x69, 0x307], 0x1E9E: [0x73, 0x73]}):
            with self.assertRaisesRegex(ValueError, "by hand"):
                tables.by_hand(lowercase)

    def test_a_number_too_large_for_its_type_is_refused(self):
        text = "const ROW_OF: &[u8; 1] = &[\n    0,\n];"
        with self.assertRaisesRegex(ValueError, "ROW_OF has 256, which is no u8"):
            tables.written(text, "1.0.0", {"ROW_OF": [256]})
        self.assertIn("&[u8; 2] = &[\n    7, 255,\n]", tables.written(text, "1.0.0", {"ROW_OF": [7, 255]}))


if __name__ == "__main__":
    unittest.main()
