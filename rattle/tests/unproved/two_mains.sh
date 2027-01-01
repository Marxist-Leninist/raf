#!/bin/bash
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0

# A crate with a root `fn main` gets std's default allocator, so a build of a program whose library
# has one fails. It says which `main` to remove, and leaves the error about any other two items
# as it was. Nothing is accepted or refused that wasn't before: this only checks the words.
set -euo pipefail

rattle=$(realpath -s "$RATTLE")
library=$(realpath -s "$(dirname "$0")/../../library")
mkdir -p "$1"
cd "$1"

libraries=(core os access heap global alloc std)
built=()
for name in "${libraries[@]}"; do
    # Bazel has each crate's files in its folder, and `make-std.sh` has all in one.
    built+=("$name=${RATTLE_STD:-$library/$name}/$name.rti")
done

build() {
    "$rattle" build --unproved --crate-name app --output app \
        --library-crates "$(IFS=,; echo "${libraries[*]}")" "${built[@]}" "$@" 2> errors
}

# refused WORD.. : the last build failed, and what it printed is these lines.
refused() {
    ! build "$@" || { echo "built: $*"; exit 1; }
}

printed() {
    diff <(printf '%s\n' "$@") errors
}

head="error: only a program may have a \`fn main\` at its root, but"
low="the library \`low\` has one at low.rt:3"
other="the library \`other\` has one at other.rt:2"
one="help: remove the library's \`main\` or rename it"
two="help: remove the libraries' \`main\`s or rename them"

cat > app.rt <<'END'
fn main() -> u8 { low::get() }
END
cat > low.rt <<'END'
pub fn get() -> u8 { 0 }

fn main() {}
END

# A program and its library.
refused low=low.rt,core,std app=app.rt,core,std,low
printed "$head $low (the program's is at app.rt:1)" "$one"

# A dependency of a dependency.
echo 'pub fn get() -> u8 { low::get() }' > mid.rt
echo 'fn main() -> u8 { mid::get() }' > over.rt
refused low=low.rt,core,std mid=mid.rt,core,std,low app=over.rt,core,std,mid
printed "$head $low (the program's is at over.rt:1)" "$one"

# Two libraries, under a program with an allocator of its own and under one without.
printf 'pub fn get() -> u8 { 0 }\nfn main() {}\n' > other.rt
echo 'fn main() -> u8 { low::get() + other::get() }' > both.rt
refused low=low.rt,core,std other=other.rt,core,std app=both.rt,core,std,low,other
printed "$head $low and $other (the program's is at both.rt:1)" "$two"
cat > own.rt <<'END'
#[global_allocator]
static HEAP: std::alloc::Heap = std::alloc::Heap;
fn main() -> u8 { low::get() + other::get() }
END
refused low=low.rt,core,std other=other.rt,core,std app=own.rt,core,std,low,other
printed "$head $low and $other" "$two"

# The same with the allocator declared in a module within a module.
cat > deep.rt <<'END'
mod outer {
    pub mod inner {
        #[global_allocator]
        static HEAP: std::alloc::Heap = std::alloc::Heap;
    }
}
fn main() -> u8 { low::get() + other::get() }
END
refused low=low.rt,core,std other=other.rt,core,std app=deep.rt,core,std,low,other
printed "$head $low and $other" "$two"

# Two declared allocators are two items with one id, with a `main` in a library or not.
cat > held.rt <<'END'
#[global_allocator]
static HEAP: std::alloc::Heap = std::alloc::Heap;

pub fn get() -> u8 { 0 }
END
cat > twice.rt <<'END'
#[global_allocator]
static HEAP: std::alloc::Heap = std::alloc::Heap;
fn main() -> u8 { held::get() }
END
for main in '' 'fn main() {}'; do
    echo "$main" >> held.rt
    refused held=held.rt,core,std app=twice.rt,core,std,held
    grep -q '^error: two items have the id ' errors
done

# Without the library's `main`, the program builds and runs.
sed -i 's/^fn main() {}$/fn start() {}/' low.rt
build low=low.rt,core,std app=app.rt,core,std,low
./app
