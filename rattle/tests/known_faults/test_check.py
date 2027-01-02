# Copyright 2026 The TwinRattle authors
# SPDX-License-Identifier: Apache-2.0

"""Run with python3 test_check.py, on Linux or macOS. Needs neither Rattle nor rustc: a script stands in for each."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import check

# Builds the empty program, and does with any other what its MODE says.
STAND_IN = """#!/bin/sh
echo "$*" >> "${0%/*}/calls"
case "$1 $MODE" in "bodies no bodies") echo "error: too hard" >&2; exit 1;; interface*|bodies*) exit 0;; esac
for word; do
    case "$before" in --output|-o) out=$word;; esac
    case "$word" in *empty.rs*) empty=yes;; esac
    before=$word
done
if [ "$empty" = yes ] && [ "$MODE" != nothing ]; then MODE='exit 0'; fi
case "$MODE" in
    exit*) printf '#!/bin/sh\\n%s\\n' "$MODE" > "$out"; chmod +x "$out";;
    hangs) exec sleep 30;;
    crashes) echo 'error: half a message' >&2; kill -s SEGV $$;;
    silent) exit 1;;
    bug) echo 'error: compiler bug: lost' >&2; exit 1;;
    nothing) echo 'error: no library' >&2; exit 1;;
    *) echo "error: $MODE" >&2; exit 1;;
esac
"""


@unittest.skipIf(os.name == "nt", "the stand-ins are shell scripts")
class Check(unittest.TestCase):
    def check(self, mode, *options, ours="error: too new", today="refused", rustc="status 3",
              std=True, machine=("Linux", "x86_64")):
        """The exit status, the text, and the file afterwards, for one program whose recorded answer is given."""
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "001").mkdir()
            for file in ("main.rt", "twin.rs"):
                (folder / "001" / file).write_text("", encoding="utf-8")
            item = dict(program="001", documented="a fault", rustc=rustc, today=today, ours=ours)
            (folder / "answers.json").write_text(json.dumps([item]), encoding="utf-8")
            for compiler in ("rattle", "rustc"):
                (folder / compiler).write_text(STAND_IN, encoding="utf-8")
                (folder / compiler).chmod(0o755)
                # A Mac can take longer than BUILD_LIMIT to start a new file for the first time.
                subprocess.run([folder / compiler], stderr=subprocess.DEVNULL)
            (folder / "calls").unlink()
            said = io.StringIO()
            with mock.patch.object(check, "HERE", name), mock.patch.object(check, "BUILD_LIMIT", 2), \
                    mock.patch.dict(os.environ, MODE=mode, PATH=name + os.pathsep + os.environ["PATH"]), \
                    mock.patch.object(sys, "argv", ["", "--rattle", name + "/rattle", *(["--std", name] if std else []), *options]), \
                    mock.patch.object(check.platform, "system", return_value=machine[0]), \
                    mock.patch.object(check.platform, "machine", return_value=machine[1]), \
                    contextlib.redirect_stdout(said):
                try:
                    status = check.main()
                except SystemExit as stop:
                    status = stop.code
            calls = folder / "calls"
            self.calls = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
            return status, said.getvalue(), json.loads((folder / "answers.json").read_text(encoding="utf-8"))[0]

    def test_the_recorded_answer_passes(self):
        self.assertEqual(self.check("too new")[0], 0)
        self.assertEqual(self.check("exit 4", ours="status 4", today="differs")[0], 0)

    def test_on_a_mac_it_builds_the_library_and_the_programs_for_it(self):
        self.assertEqual(self.check("too new", std=False, machine=("Darwin", "arm64"))[0], 0)
        self.assertEqual([call.split()[0] for call in self.calls], ["interface", "bodies"] * 7 + ["build", "build"])
        self.assertTrue(all("--target arm64-macos" in call for call in self.calls), self.calls)
        here = self.calls[0].partition(" --output ")[2].partition(".rti --codegen-output ")[0]  # may hold a space
        core = here + ".rti"
        self.assertIn("interface --output {0}.rti --codegen-output {0}.rtc ".format(here), self.calls[0])
        self.assertIn("bodies --output {0}.rtb --export-output {0}.rtg ".format(here), self.calls[1])
        self.assertIn(" --interface {0}.rti --codegen-interface {0}.rtc ".format(here), self.calls[2])
        rattle = os.path.dirname(tempfile.gettempdir())  # two folders above the one that stands for known_faults
        names = "core os access heap global alloc std".split()
        for at, name in enumerate(names):
            for call in self.calls[2 * at:2 * at + 2]:
                self.assertIn(" --library-crates %s --crate-name %s " % (",".join(names), name), call)
                self.assertTrue(call.endswith(" " + os.path.join(rattle, "library", name, "src", "lib.rt")), call)
                self.assertEqual((call.count(" --interface "), call.count(" --codegen-interface ")), (at, at))
                self.assertEqual("--interface %s " % core in call, at > 0)
        for call in self.calls[14:]:
            self.assertIn(" core=%s " % core, call)

    def test_a_library_that_does_not_build_is_no_refusal(self):
        status, _, item = self.check("no bodies", "--update", std=False, machine=("Darwin", "arm64"))
        self.assertEqual(status, "Our compiler doesn't build the library: bodies of core: status 1, error: too hard")
        self.assertEqual((item["ours"], len(self.calls)), ("error: too new", 2))

    def test_elsewhere_it_needs_the_library_and_names_no_target(self):
        for machine in (("Linux", "x86_64"), ("Linux", "arm64"), ("Darwin", "x86_64")):
            with self.subTest(machine=machine):
                self.assertEqual(self.check("too new", machine=machine)[0], 0)
                self.assertEqual([call.split()[0] for call in self.calls], ["build", "build"])
                self.assertFalse(any("--target" in call for call in self.calls), self.calls)
                with contextlib.redirect_stderr(io.StringIO()) as said:
                    self.assertEqual(self.check("too new", std=False, machine=machine)[0], 2)
                self.assertIn("the following arguments are required: --std", said.getvalue())
                self.assertEqual(self.calls, [])

    def test_a_breakdown_is_no_refusal(self):
        for mode in ("hangs", "crashes", "silent", "bug"):
            for options in ([], ["--update"]):
                with self.subTest(mode=mode, options=options):
                    status, _, item = self.check(mode, *options)
                    self.assertIn("001, our compiler: broken", str(status))
                    self.assertEqual(item["ours"], "error: too new")

    def test_a_missing_library_is_no_refusal(self):
        status = self.check("nothing", ours="error: no library")[0]
        self.assertIn("Our compiler doesn't build an empty program", str(status))

    def test_a_breakdown_of_rustc_is_no_refusal(self):
        # The stand-ins do the same, so Rattle's part is replaced here.
        with mock.patch.object(check, "with_rattle", side_effect=lambda *a: ("status 0", "")):
            for mode in ("hangs", "crashes", "bug"):
                with self.subTest(mode=mode):
                    status = self.check(mode, "--rustc", ours="status 0", today="differs", rustc="refused")[0]
                    self.assertIn("001, rustc: broken", str(status))
            status = self.check("nothing", "--rustc", ours="status 0", today="differs", rustc="refused")[0]
            self.assertIn("rustc doesn't build an empty program", str(status))

    def test_another_error_or_another_ending_is_a_change(self):
        status, said, _ = self.check("another reason")
        self.assertEqual(status, 1)
        self.assertIn("error: another reason", said)
        status, said, _ = self.check("exit 5", ours="status 4", today="differs")
        self.assertEqual(status, 1)
        self.assertIn("status 5", said)

    def test_a_fault_that_is_gone_is_a_change(self):
        status, said, _ = self.check("exit 3", ours="status 4", today="differs")
        self.assertEqual(status, 1)
        self.assertIn("as rustc", said)

    def test_update_writes_the_new_answer(self):
        status, _, item = self.check("exit 3", "--update", ours="status 4", today="differs")
        self.assertEqual((status, item["today"], item["ours"]), (0, "as rustc", "status 3"))


if __name__ == "__main__":
    unittest.main()
