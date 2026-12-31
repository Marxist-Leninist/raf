#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# A file that is saved while a step runs leaves no answer: the step says which file, ends with 4, and writes nothing.
source "$(dirname "$0")/steps.sh"
library=lib

# edited STEP ARGUMENT... FILE: once the step has read lib.rt, it waits for part.rt, a pipe, and lib.rt gets another text
# meanwhile. It has to end with 4, say that FILE changed, and write nothing.
edited() {
  local status=0
  rm -f "$work/part.rt" "$work/lib.$1"
  printf 'mod part;\n%s\n' "$text" > "$work/lib.rt"
  mkfifo "$work/part.rt"
  {
    exec 3> "$work/part.rt"
    printf 'mod part;\n%s\n// edit\n' "$text" > "$work/saved"
    mv "$work/saved" "$work/lib.rt"
    echo '// none' > "$work/saved"
    mv "$work/saved" "$work/part.rt"
    echo '// none' >&3
  } &
  step "$1" lib "${@:2}" 2> "$work/errors" || status=$?
  [ $status = 4 ] && grep -q '^// edit' "$work/lib.rt" && grep -qF "${!#} changed while this step ran" "$work/errors" &&
    [ ! -e "$work/lib.$1" ] || {
    echo "expected status 4 and that ${!#} changed, from: $*, got $status"
    cat "$work/errors"
    kill $! 2> /dev/null || true # It may wait for a reader still.
    exit 1
  }
  wait $!
}

step logic lib "${logic[@]}"
text='pub fn one() -> u8 { 1 }'

# The source of a crate, in each step that reads it.
edited interface "$work/lib.rt"
edited mir "$work/lib.rt"

# A step that was told to keep no record of its inputs reads them just as much.
edited contracts "${logic[@]}" --checked-logic "$work/lib.logic" --untracked "$work/lib.rt"

# A symbolic link is followed, so an edit of what it leads to counts too.
ln -s lib.rt "$work/lib.rt.link.rt"
edited interface "$work/lib.rt.link.rt"

# Without a writer, the same step is fine.
printf '%s\n' "$text" > "$work/lib.rt"
step interface lib "$work/lib.rt"
step contracts lib "${logic[@]}" --checked-logic "$work/lib.logic" --untracked "$work/lib.rt"

# A pipe gives its text once. What the step was given as a descriptor can't be another now, so it isn't read again.
printf '%s\n' "$text" | step interface lib /dev/stdin || { echo "a source on standard input was refused"; exit 1; }
step interface lib <(printf '%s\n' "$text") || { echo "a source in <(..) was refused"; exit 1; }

# refuses FILE STEP ARGUMENT...: the step ends by itself, with 4, says that FILE is a pipe now, and writes nothing.
refuses() {
  local status=0
  rm -f "$work/lib.$2"
  timeout 100 "$RATTLE" "$2" --crate-name lib --library-crates "$library" --output "$work/lib.$2" "${@:3}" \
    2> "$work/errors" || status=$?
  [ $status = 4 ] && grep -qF "$1, which is a pipe or a device now, may have changed" "$work/errors" &&
    [ ! -e "$work/lib.$2" ] || {
    echo "expected status 4 and that $1 is a pipe now, from: ${*:2}, got $status"
    cat "$work/errors"
    exit 1
  }
}

# At any other path there may have been a file before, so a pipe is no answer, and the step doesn't wait for more text.
mkfifo "$work/pipe.rt"
printf '%s\n' "$text" > "$work/pipe.rt" &
refuses "$work/pipe.rt" interface "$work/pipe.rt"

# The step has read the file, and waits for its antt file, when a pipe takes the file's place.
mkfifo "$work/Lib.antt" "$work/new.rt"
{
  exec 3> "$work/Lib.antt"
  mv "$work/new.rt" "$work/lib.rt"
  echo '-- none' > "$work/saved"
  mv "$work/saved" "$work/Lib.antt"
  echo '-- none' >&3
} &
refuses "$work/lib.rt" contracts "${logic[@]}" --checked-logic "$work/lib.logic" --untracked "$work/lib.rt" \
  --antt "Lib.antt=$work/Lib.antt"
