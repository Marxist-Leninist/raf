#!/bin/bash
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

# What a proof knows of a type's invariant after a loop that changes the value, from the example in issue #1487.
source "$(dirname "$0")/../steps.sh"
library=app

cat > "$work/main.rt" << 'END'
struct Shelf { total: u8, ghost within: { total ≤ 100 } }
impl Shelf {
    fn in_the_loop(&mut self, mut n: u8) {
        while n > 0 {
            n -= 1;
            if self.total < 100 { self.total += 1; }
        }
    }
    fn in_a_variable(&mut self, mut n: u8) {
        let mut total = self.total;
        while n > 0 {
            n -= 1;
            if total < 100 { total += 1; }
        }
        if total <= 100 { self.total = total; }
    }
    fn mended_after(&mut self, mut n: u8) {
        while n > 0 {
            n -= 1;
            if self.total < 200 { self.total += 1; }
        }
        if self.total > 100 { self.total = 100; }
    }
    fn never_mended(&mut self, mut n: u8) {
        while n > 0 {
            n -= 1;
            if self.total < 200 { self.total += 1; }
        }
    }
}
END
echo 'pub from native.List use lengths as default_tactic' > "$work/Lib.antt"
cat > "$work/Invariants.antt" << 'END'
from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use ◌≤◌
from Rattle.app.crate.given use impl-Shelf-in_the_loop-given, impl-Shelf-never_mended-given

abbrev pub impl-Shelf-in_the_loop {𝓁} : impl-Shelf-in_the_loop-given {𝓁, _}
impl-Shelf-in_the_loop = record { loop-n = λ now. now.self.old.total ≤ 100 }

abbrev pub impl-Shelf-never_mended {𝓁} : impl-Shelf-never_mended-given {𝓁, _}
impl-Shelf-never_mended = record { loop-n = λ now. now.self.old.total ≤ 100 }
END
invariants=(--antt "Invariants.antt=$work/Invariants.antt")

proving_step() {
  step "$1" app "$work/main.rt" "${logic[@]}" --untracked "${@:2}"
}

# proves FUNCTION OPTION...
proves() {
  proving_step theorem --contracts "$work/app.contracts" --antt "Lib.antt=$work/Lib.antt" --only "impl-Shelf-$1" "${@:2}"
}

# refused GOAL FUNCTION OPTION...: this goal is open, and no other.
refused() {
  if ! fails proves "${@:2}" || [ "$(sed -n 's/^ *goal \([^, ]*\).*/\1/p' "$work/errors")" != "$1" ]; then
    echo "expected only the open goal: $1"
    cat "$work/errors"
    exit 1
  fi
}

proving_step contracts

# Every turn keeps the invariant, but of the field the proof knows only what the loop's own invariant says: nothing,
# until Invariants.antt gives it. If a step learns to find it by itself, this refusal goes with the line after it, and
# the rest has to stay.
refused invariant_of-self in_the_loop
grep -qF "each loop's invariant is ⊤ until Invariants.antt gives these" "$work/errors"
# Behind a `&mut`, `old` is the value at this point of the loop.
proves in_the_loop "${invariants[@]}"

# A loop that changes a variable loses nothing of `self`, and the `if` after it says what the variable has to be.
proves in_a_variable

# A loop may break the type's invariant if what follows mends it, so the invariant can't be asked of every loop.
proves mended_after

# If nothing mends it, `total` can end at 200, so this has to stay refused whatever `prove` learns.
refused invariant_of-self never_mended
refused loop-n-preserved never_mended "${invariants[@]}"
