# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

"""GUIDE.md ends with a table of what is not there yet. A command that has been added since has to leave it.
And where the README or the guide writes a command with an option, that command has the option.

Run: python3 -m unittest discover -s tests -v
"""

import re
import unittest
from pathlib import Path
from unittest import mock

from test_cargo_rattle import SCRIPT, run_cargo_rattle

OPTION = re.compile(r"(?<![\w-])--?[a-zA-Z][\w-]*")
COMMAND = re.compile(r"(?:\+\S+ )?((?:fuzz |toolchain )?[^\s-]\S*) (.*)")


def missing_commands():
    """The names in the table's first column, of the rows that hold nothing but names."""
    text = (SCRIPT.parent / "GUIDE.md").read_text(encoding="utf-8")
    table = text.split("## What is not there yet\n", 1)[1].split("\n## ", 1)[0]
    cells = [line.split("|")[1].strip() for line in table.splitlines() if line.startswith("| ")]
    return [name for cell in cells if re.fullmatch(r"`[^`]+`(, `[^`]+`)*", cell) for name in re.findall(r"`([^`]+)`", cell)]


def written_options():
    """({command: {option: "FILE:LINE"}}, commands) of each `COMMAND ... --option` and `cargo rattle COMMAND ... --option`
    on one line. The second has those that are written with `cargo rattle`. What follows ` -- ` belongs to another program,
    and what follows ` #` is a comment."""
    found, ours = {}, set()
    for file in ("README.md", "GUIDE.md"):
        for number, line in enumerate((SCRIPT.parent / file).read_text(encoding="utf-8").splitlines(), 1):
            for words in re.findall(r"`([^`]+)`", line) + re.findall(r"^ *\$? ?(cargo rattle [^`]+)$", line):
                command = COMMAND.fullmatch(words.removeprefix("cargo rattle "))
                for option in OPTION.findall(re.split(r"(?:^| )-- | #", command.group(2))[0]) if command else ():
                    found.setdefault(command.group(1), {}).setdefault(option, "%s:%d" % (file, number))
                    if words.startswith("cargo rattle "):
                        ours.add(command.group(1))
    return found, ours


def wrong_options():
    """What the pages write and `--help` doesn't have: a line for each command that is no command, or for its option."""
    wrong = []
    found, ours = written_options()
    for name, options in found.items():
        code, out, err = run_cargo_rattle(*name.split(), "--help")
        has = OPTION.findall("\n".join(re.findall(r"^  (-.*?)(?:  |$)", out, re.MULTILINE)))  # not one that a sentence names
        if code == 0:
            wrong += ["%s: `%s` has no %s" % (place, name, option) for option, place in options.items() if option not in has]
        elif name in ours:  # else it can be `rustc` or `cp`
            wrong.append("%s: `cargo rattle %s` is no command" % (min(options.values()), name))
    return wrong


class DocsCommands(unittest.TestCase):
    def test_no_command_is_in_the_table_of_what_is_not_there_yet(self):
        names = missing_commands()
        self.assertIn("doc", names)  # the table was found and read
        for name in names:
            with self.subTest(name):
                code, _, err = run_cargo_rattle(name, "--help")
                self.assertNotEqual(code, 0, "`cargo rattle %s` exists" % name)
                self.assertIn("invalid choice", err)

    def test_a_command_has_the_options_that_the_pages_write_after_it(self):
        found, ours = written_options()
        self.assertIn("--release", found["build"])  # a span in a sentence was read
        self.assertIn("--sample-size", found["bench"])  # and a line of a block
        self.assertTrue(any(place.startswith("GUIDE.md:") for options in found.values() for place in options.values()))
        self.assertIn("build", ours)
        self.assertEqual(wrong_options(), [])

    def test_a_wrong_name_or_option_is_found(self):
        for words, wrong in (("cargo rattle biuld --release", "`cargo rattle biuld` is no command"),
                             ("cargo rattle Build --release", "`cargo rattle Build` is no command"),
                             ("cargo rattle +preview4 biuld --release", "`cargo rattle biuld` is no command"),
                             ("cargo rattle fuzz rum --jobs 2", "`cargo rattle fuzz rum` is no command"),
                             ("cargo rattle build --relaese", "`build` has no --relaese"),
                             ("vendor --out DIR", "`vendor` has no --out"),
                             ("cargo rattle build --release  # not --debug", None), ("cp -p A B", None)):
            with mock.patch.object(Path, "read_text", return_value="Run `%s`.\n" % words):
                self.assertEqual(wrong_options(), ["README.md:1: " + wrong] if wrong else [], words)


if __name__ == "__main__":
    unittest.main()
