#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
"""Does every edit of the library's variants still find its text, and does the night run every group?

    python3 -B tools/ci/variant_edits.py [--root FOLDER]

rattle/tests/programs/library_variants.sh breaks the library on purpose: `edit FILE OLD NEW`. A change
to the library can take OLD away, and then the group fails before it checks anything. Most groups are
not in the list that variants.sh runs by itself, so only nightly.yml runs them.

This runs the functions of library_variants.sh with their real `edit` on a copy of the files, and with
`refuses`, `proves` and `fails` only putting the files back. It needs bash and no compiler. It does not
say whether a variant is still refused: only a build says that.
"""
import argparse
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

PROGRAMS = "rattle/tests/programs"
CRATES = ("access", "alloc", "arena", "bump", "core", "global", "heap", "os", "std")
NIGHTLY = ".github/workflows/nightly.yml"

HARNESS = r"""
set -euo pipefail
work=$1 here=$2 script=$3
edited=() missing=0 edits=0
exec 3>&1
restore() {
    for file in ${edited[@]+"${edited[@]}"}; do cp "$work/original/$file" "$here/$file"; done
    edited=()
}
edit() {
    edits=$((edits + 1))
    local text
    if ! text=$(cat "$here/$1" 2> /dev/null); then echo "$group: no file $1" >&3; missing=$((missing + 1)); return 0; fi
    if [[ $text != *"$2"* ]]; then printf '%s: %s does not have: %s\n' "$group" "$1" "$2" >&3; missing=$((missing + 1)); return 0; fi
    mkdir -p "$work/original/$(dirname "$1")"
    [[ -e $work/original/$1 ]] || cp "$here/$1" "$work/original/$1"
    edited+=("$1")
    # One copy at a time, not ${text//"$2"/"$3"} as library_variants.sh does it: bash 3.2, which a Mac has, is very slow at that.
    local rest=$text changed=
    while [[ -n $2 && $rest == *"$2"* ]]; do
        changed+=${rest%%"$2"*}$3
        rest=${rest#*"$2"}
    done
    printf '%s\n' "$changed$rest" > "$here/$1"
}
source "$script"
# after the script, which defines these itself
refuses() { restore; }
proves() { restore; }
fails() { restore; }
build() { :; }
build_crate() { :; }
for name in $(declare -F | awk '$3 ~ /^check_/ { print $3 }'); do
    group=${name#check_}
    # a group may also look at what the build said; there is none here, and only the edits count
    "$name" > /dev/null 2>&1 || true
    restore
done
echo "$edits edits, $missing without their text"
((edits > 0 && missing == 0))
"""


def copy_followed(source, target):
    """Copy a file, or what it points at where Git wrote a symbolic link as a file that holds the path (Windows)."""
    source = pathlib.Path(source)
    with source.open("rb") as file:
        start = file.read(1024)
    if start.startswith(b"../") and b"\n" not in start:
        pointed = source.parent / start.decode("utf-8")
        if pointed.is_file():
            source = pointed
    shutil.copy(source, target)


def functions(text):
    return re.findall(r"^check_([a-z0-9_]+)\(\)", text, re.M)


def groups_of_the_night(root):
    """The groups that variants.sh does not run by itself."""
    programs = root / PROGRAMS
    main = (programs / "variants.sh").read_text(encoding="utf-8")
    default = re.search(r'programs=\$\{VARIANTS:-"([^"]*)"\}', main).group(1).split()
    texts = [main] + [(programs / name).read_text(encoding="utf-8")
                      for name in re.findall(r'^source "\$scripts/([^"]+)"', main, re.M)]
    # a function that another calls runs with it
    called = {name for text in texts for name in re.findall(r"^\s+check_([a-z0-9_]+)\s*$", text, re.M)}
    return sorted({name for text in texts for name in functions(text)} - set(default) - called - {"in_copy"})


def nightly_problems(root):
    text = (root / NIGHTLY).read_text(encoding="utf-8")
    listed = [name for line in re.findall(r'^\s+groups: "([^"]*)"\s*$', text, re.M) for name in line.split()]
    want = groups_of_the_night(root)
    problems = [f"{NIGHTLY}: no shard runs the variant group {name}" for name in want if name not in listed]
    problems += [f"{NIGHTLY}: {name} is not a variant group that needs a shard" for name in sorted(set(listed) - set(want))]
    problems += [f"{NIGHTLY}: {name} runs twice" for name in sorted({n for n in listed if listed.count(n) > 1})]
    return problems


def run_edits(root):
    """(exit status, output) of the variants' edits on a copy of the files they change."""
    with tempfile.TemporaryDirectory(prefix="variant-edits-") as folder:
        work = pathlib.Path(folder)
        here = work / "programs"
        shutil.copytree(root / PROGRAMS, here, copy_function=copy_followed)
        for crate in CRATES:
            if (root / "rattle/library" / crate).is_dir():
                shutil.copytree(root / "rattle/library" / crate, here / crate, copy_function=copy_followed)
        if (root / "rattle/tests/library/promised").is_dir():
            shutil.copytree(root / "rattle/tests/library/promised", here / "promised", copy_function=copy_followed)
        done = subprocess.run(["bash", "-c", HARNESS, "variant_edits", work.as_posix(), here.as_posix(),
                               (here / "library_variants.sh").as_posix()], capture_output=True, text=True, encoding="utf-8")
        return done.returncode, done.stdout + done.stderr


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=pathlib.Path(__file__).resolve().parents[2], type=pathlib.Path)
    args = parser.parse_args(argv)
    status, said = run_edits(args.root)
    print(said, end="")
    problems = nightly_problems(args.root)
    for problem in problems:
        print(problem)
    return 1 if status or problems else 0


if __name__ == "__main__":
    sys.exit(main())
