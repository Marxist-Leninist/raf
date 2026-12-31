#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
"""Write core's tables of Unicode from what Rust's library says of each character.

    python3 tools/unicode/tables.py                    # write the two files, with the `rustc` on the PATH
    python3 tools/unicode/tables.py --rustc PATH       # with another one
    python3 tools/unicode/tables.py --check            # write nothing, and fail if a file would change

It replaces the arrays in rattle/library/core/src/third_party/unicode and leaves the rest of the files alone.
README.md says what to do after an update."""
import argparse
import pathlib
import re
import subprocess
import sys
import tempfile
import textwrap

HERE = pathlib.Path(__file__).resolve().parent
FOLDER = HERE.parents[1] / "rattle/library/core/src/third_party/unicode"
FILES = ("properties.rt", "tables.rt")
CODES = 0x110000
# What a code that is no character has: it is escaped.
NO_CHARACTER = 1 << 6
# The longest line of each array. They differ, so that an update shows only what is new.
WIDTHS = {"PAGE_OF": 99, "ROW_OF": 99, "CELL_OF": 99, "CELLS": 100, "LONG_UPPERCASE": 120}
RUN_WIDTH = 112
ARRAY = re.compile(r"(const (\w+): &\[(u\d+); )\d+(\] = &\[\n)(.*?)(\n\];)", re.S)
LONG = re.compile(r'(const (LONG_UPPERCASE): &str = "\\\n)(.*?)(";)', re.S)
VERSION = re.compile(r"(Generated data of Unicode )\d+\.\d+\.\d+")


def ask(rustc):
    """The version of Unicode in that compiler's library, its properties by code, and its two maps of cases."""
    with tempfile.TemporaryDirectory() as folder:
        program = pathlib.Path(folder) / "characters"
        subprocess.run([rustc, "--edition", "2021", "-O", "-o", program, HERE / "characters.rs"], check=True)
        lines = subprocess.run([program], check=True, capture_output=True, text=True).stdout.splitlines()
    properties, lowercase, uppercase = [NO_CHARACTER] * CODES, {}, {}
    for line in lines[1:]:
        code, byte, lower, upper = line.split()
        code = int(code, 16)
        properties[code] = int(byte, 16)
        lowercase[code] = [int(it, 16) for it in lower.split(",")]
        uppercase[code] = [int(it, 16) for it in upper.split(",")]
    return lines[0], properties, lowercase, uppercase


def blocks(items, size):
    """Splits a list into blocks and keeps each once. Gives the block at each place, and the kept ones in a row."""
    numbers, places, kept = {}, [], []
    for start in range(0, len(items), size):
        block = tuple(items[start : start + size])
        if block not in numbers:
            numbers[block] = len(numbers)
            kept += block
        places.append(numbers[block])
    return places, kept


def tree(properties):
    words = [int.from_bytes(bytes(properties[it : it + 8]), "little") for it in range(0, CODES, 8)]
    places, cells = blocks(words, 2)
    places, cell_of = blocks(places, 8)
    page_of, row_of = blocks(places, 32)
    return {"PAGE_OF": page_of, "ROW_OF": row_of, "CELL_OF": cell_of, "CELLS": cells}


def runs(cases):
    """The runs of codes whose other case is equally far away, with every code or every other one, and where each
    run's first code leads."""
    cases = {code: other[0] for code, other in cases.items() if len(other) == 1 and other[0] != code}
    shifts = {code: other - code for code, other in cases.items()}
    starts, targets, last = [], [], -1
    for first in sorted(cases):
        if first <= last:
            continue
        reached = 0
        for each in (1, 2):
            end = first
            while end + each - first < 0x80 and shifts.get(end + each) == shifts[first]:
                # A run passes over the code between two of its own, so that one may not have another case.
                if each == 2 and end + 1 in shifts:
                    break
                end += each
            if (end - first) // each > reached:
                reached, last, step = (end - first) // each, end, each
        if not reached:
            last, step = first, 1
        starts.append(first << 8 | (0x80 if step == 2 else 0) | last - first)
        targets.append(cases[first])
    return starts, targets


def arrays(properties, lowercase, uppercase):
    result = tree(properties)
    result["LOWERCASE_RUNS"], result["LOWERCASE_TARGETS"] = runs(lowercase)
    result["UPPERCASE_RUNS"], result["UPPERCASE_TARGETS"] = runs(uppercase)
    result["LONG_UPPERCASE"] = [[code, *other] for code, other in sorted(uppercase.items()) if len(other) > 1]
    return result


def by_hand(lowercase):
    """Refuses a longer lowercase that `to_lowercase` in char/unicode.rt doesn't have: no table holds those."""
    longer = {code: other for code, other in lowercase.items() if len(other) > 1}
    if longer != {0x130: [0x69, 0x307]}:
        raise ValueError(f"the longer lowercases are now {longer}: change `to_lowercase` in char/unicode.rt by hand")


def spelled(name, items):
    if name == "LONG_UPPERCASE":
        words = ["".join(f"\\u{{{code:x}}}" for code in word) for word in items]
        lines = lined(words, WIDTHS[name] - 2)
        return " \\\n".join(lines) + " "
    if name.endswith("_OF"):
        words = [f"{it}," for it in items]
    else:
        digits = {"CELLS": 16, "RUNS": 8, "TARGETS": 5}[name.split("_")[-1]]
        words = [f"{it:#0{digits + 2}x}," for it in items]
    return "\n".join(lined(words, WIDTHS.get(name, RUN_WIDTH)))


def lined(words, width):
    return textwrap.wrap(" ".join(words), width, initial_indent="    ", subsequent_indent="    ")


def written(text, version, new):
    """The text of a file with the new arrays in place of its own."""

    def array(found):
        head, name, kind, middle, _, end = found.groups()
        items = new[name]
        if max(items) >> int(kind[1:]):
            raise ValueError(f"{name} has {max(items)}, which is no {kind}: give it a larger type by hand")
        return f"{head}{len(items)}{middle}{spelled(name, items)}{end}"

    text = ARRAY.sub(array, text)
    text = LONG.sub(lambda it: it[1] + spelled(it[2], new[it[2]]) + it[4], text)
    return VERSION.sub(lambda it: it[1] + version, text)


def changes(texts, version, new):
    """The files of TEXTS, {name: old text}, that would change, with their new text. Fails where it didn't look: a file
    that doesn't say its version of Unicode, or an array that no declaration was found for."""
    missing, changed = set(new), {}
    for name, old in texts.items():
        if not VERSION.search(old):
            raise ValueError(f"{name} doesn't say which version of Unicode it has")
        for pattern in (ARRAY, LONG):
            missing.difference_update(found[2] for found in pattern.finditer(old))
        text = written(old, version, new)
        if text != old:
            changed[name] = text
    if missing:
        raise ValueError(f"could not find the arrays {', '.join(sorted(missing))} in {' and '.join(texts)}")
    return changed


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rustc", default="rustc", help="the compiler to ask")
    parser.add_argument("--check", action="store_true", help="write nothing, and fail if a file would change")
    options = parser.parse_args(arguments)

    version, *characters = ask(options.rustc)
    by_hand(characters[1])
    new = arrays(*characters)
    changed = changes({name: (FOLDER / name).read_text(encoding="utf-8") for name in FILES}, version, new)
    if not options.check:  # only now: a fault in the second file leaves the first one as it was
        for name, text in changed.items():
            (FOLDER / name).write_text(text, encoding="utf-8", newline="\n")
    verb = "would change" if options.check else "changed"
    print(f"Unicode {version}: " + (f"{verb} {' and '.join(changed)}" if changed else "nothing changes"))
    counts = {"pages": max(new["PAGE_OF"]) + 1, "rows": max(new["ROW_OF"]) + 1, "cells": max(new["CELL_OF"]) + 1}
    print("blocks for Properties.antt: " + ", ".join(f"{name} {count}" for name, count in counts.items()))
    return 1 if changed and options.check else 0


if __name__ == "__main__":
    sys.exit(main())
