#!/bin/bash
# Copyright 2026 Open Rattle contributors
# SPDX-License-Identifier: Apache-2.0

# Checks what the lint step warns about, what it leaves alone, and how an attribute sets a lint.
set -euo pipefail

rattle=$(realpath -s "$RATTLE")
mkdir -p "$1"
cd "$1"

# The crates below, each as NAME=ROOT.
below=()

# lint FILE
lint() {
    "$rattle" lint --crate-name app --output app.lints "$1" "${below[@]}" 2> printed
}

# marked FILE LINT: the step warns of that lint at just the places that a `// ^` below them marks, in order.
marked() {
    lint "$1" || { echo "$1 should only warn"; cat printed; exit 1; }
    shorten printed | grep -F "[$2]" | sed 's/ .*//' > found || true
    awk -v file="$1" '
        { at = 0; text = $0
          if (text ~ /^ *\/\/ [ ^]*\^/) { while ((next_at = index(substr(text, at + 1), "^")) > 0) { at += next_at; print file ":" line ":" at } }
          else line = NR }' "$1" > wanted
    diff wanted found || { echo "the places of $2 differ in $1"; cat printed; exit 1; }
}

# finds FILE LINE...: the step succeeds with just these warnings, each at its place, and writes what it prints.
finds() {
    lint "$1" || { echo "$1 should only warn"; cat printed; exit 1; }
    cmp printed app.lints
    shorten printed > found
    printf '%s\n' "${@:2}" | grep . > wanted || true
    diff wanted found || { echo "the warnings differ in $1"; cat printed; exit 1; }
}

# fails FILE LINE...: the same, for a crate that has an error.
fails() {
    ! lint "$1" || { echo "$1 should fail"; exit 1; }
    [[ ! -e app.lints ]]
    shorten printed > found
    printf '%s\n' "${@:2}" > wanted
    diff wanted found || { echo "the errors differ in $1"; cat printed; exit 1; }
}

# Puts each message on a line with its place.
shorten() {
    awk '/^(warning|error): / { message = $0 } $1 == "-->" { print $2 " " message }' "$1"
}

# In both kinds of file.
for file in used.rs used.rt; do
    cat > $file <<'END'
struct Point { x: u32, y: u32 }
const LIMIT: u32 = 3;
const _: u32 = 4;
static NAMES: [u32; 2] = [1, 2];
type Pair = (u32, u32);
trait Shape { fn area(&self, scale: u32) -> u32; }
impl Shape for Point { fn area(&self, scale: u32) -> u32 { self.x * self.y * scale } }
impl Point { fn swapped(self) -> Pair { let Point { x, y } = self; (y, x) } }
pub fn public(_ignored: u32) {}
#[no_mangle]
extern "C" fn exported() {}
macro_rules! call { ($name:ident) => { $name() } }
fn from_a_macro() -> u32 { 5 }
fn closures(all: &[u32]) -> u32 {
    let add = |a: u32, b: u32| a + b;
    let mut sum = 0;
    for &it in all { sum = add(sum, it); }
    match sum { 0 => 1, other if other > LIMIT => other, _ => NAMES[0] }
}
fn main() {
    let (a, b) = Point { x: 1, y: 2 }.swapped();
    let _ = closures(&[a, b, call!(from_a_macro)]);
    let shown = 7;
    println!("{shown}");
}
END
    finds $file

    cat > un$file <<'END'
fn main() {
    // A comment that has count is no use.
    let count = 1;
    let mut later: u32;
    let (first, second) = (1, 2);
    let add = |left: u32, right: u32| left + first;
    if let Some(inner) = Some(add(1, 2)) {}
    for index in 0..3 {}
}
fn helper(size: u32, _kept: u32) { helper(1, 2) }
struct Lonely;
enum Choice { One }
const SIZE: u32 = 1;
static PLACE: u32 = 1;
type Alias = u32;
pub struct Shown;
impl Shown {
    fn hidden(&self) {}
    pub fn seen(&self, depth: u32) {}
}
pub(crate) fn inside() {}
END
    finds un$file \
        "un$file:3:9 warning: unused variable: \`count\` [unused_variables]" \
        "un$file:4:13 warning: unused variable: \`later\` [unused_variables]" \
        "un$file:5:17 warning: unused variable: \`second\` [unused_variables]" \
        "un$file:6:27 warning: unused variable: \`right\` [unused_variables]" \
        "un$file:7:17 warning: unused variable: \`inner\` [unused_variables]" \
        "un$file:8:9 warning: unused variable: \`index\` [unused_variables]" \
        "un$file:10:4 warning: function \`helper\` is never used [dead_code]" \
        "un$file:10:11 warning: unused variable: \`size\` [unused_variables]" \
        "un$file:11:8 warning: struct \`Lonely\` is never used [dead_code]" \
        "un$file:12:6 warning: enum \`Choice\` is never used [dead_code]" \
        "un$file:13:7 warning: constant \`SIZE\` is never used [dead_code]" \
        "un$file:14:8 warning: static \`PLACE\` is never used [dead_code]" \
        "un$file:15:6 warning: type alias \`Alias\` is never used [dead_code]" \
        "un$file:18:8 warning: function \`hidden\` is never used [dead_code]" \
        "un$file:19:24 warning: unused variable: \`depth\` [unused_variables]" \
        "un$file:21:15 warning: function \`inside\` is never used [dead_code]"
    grep -qx 'found 16 warnings' printed
done

# In both kinds of file.
for file in kept.rs kept.rt; do
    cat > $file <<'END'
use std::cmp::Ordering;
use std::collections::{self, BTreeMap as Map, HashSet};
use std::fmt::Write;
use inner::{by_size, Shape, Unknown};
use inner::made;
use inner::*;
use other::Anything;
pub use inner::Size;
#[cfg(any())]
use inner::gone;
use std::rc::Rc as _;
mod inner {
    pub trait Shape { fn area(&self) -> u32 { 1 } }
    impl Shape for u32 {}
    pub struct Size;
    pub impl Clone for Size as by_size { fn clone(&self) -> Size { Size } }
    pub fn made() {}
    mod below { pub fn go(it: super::super::HashSet<u32>) { drop(it) } }
}
macro_rules! make { () => { made() } }
fn main() {
    make!();
    let order: Option<Ordering> = None;
    let map: collections::BTreeSet<Map<u32, u32>> = Default::default();
    drop((order, map));
}
END
    finds $file

    cat > un$file <<'END'
use std::cmp::Ordering;
use std::collections::{self, BTreeMap as Map, HashSet};
use inner::{Choice, LIMIT, Choice::One};
use crate::inner::{made, Shown, Size as Other};
mod inner;
fn main() {}
END
    rm -f inner.rs
    cat > inner.${file#*.} <<'END'
pub enum Choice { One }
pub const LIMIT: u32 = 1;
pub struct Size;
pub trait Shown {}
pub fn made() {}
END
    finds un$file \
        "un$file:1:15 warning: unused import: \`std::cmp::Ordering\` [unused_imports]" \
        "un$file:2:24 warning: unused import: \`std::collections\` [unused_imports]" \
        "un$file:2:42 warning: unused import: \`std::collections::BTreeMap\` [unused_imports]" \
        "un$file:2:47 warning: unused import: \`std::collections::HashSet\` [unused_imports]" \
        "un$file:3:21 warning: unused import: \`inner::LIMIT\` [unused_imports]" \
        "un$file:3:36 warning: unused import: \`inner::Choice::One\` [unused_imports]" \
        "un$file:4:20 warning: unused import: \`crate::inner::made\` [unused_imports]" \
        "un$file:4:41 warning: unused import: \`crate::inner::Size\` [unused_imports]"
done

# Any of these may change the variable, or it is another's `mut`.
for file in changed.rs changed.rt; do
    cat > $file <<'END'
struct Pair { a: Vec<u32>, b: (u32, [u32; 2]) }
fn set(it: &mut u32) { *it = 1; }
fn go(mut by_name: u32, mut all: Vec<u32>, mut pair: Pair, pointer: *mut u32) -> u32 {
    by_name += 1;
    all.push(by_name);
    pair.b.1[0] = 2;
    pair.a[..].reverse();
    let (mut left, mut right) = (1, 2);
    (left, right) = (right, left);
    let mut borrowed = left;
    set(&mut borrowed);
    let mut again = Pair { a: Vec::new(), b: (1, [1, 2]) };
    set(&mut (again.b).0);
    if (again).a.pop().is_some() {}
    let mut count = 0;
    let mut add = |by: u32| count += by;
    add(1);
    let mut text = String::new();
    let _ = write!(text, "{pointer:?}");
    let mut later;
    later = right;
    let mut some = Some(1);
    if let Some(it) = &mut some { *it = 2; }
    let mut other = Some(1);
    if let Some(ref mut it) = other { *it = 2; }
    borrowed + count + later
}
fn matched(mut state: Option<Vec<u32>>) {
    assert!(state.take().is_none());
}
fn main() { go(1, Vec::new(), Pair { a: Vec::new(), b: (1, [1, 2]) }, std::ptr::null_mut()); matched(None) }
END
    finds $file

    cat > un$file <<'END'
struct Pair { a: u32, b: u32 }
fn go(mut size: u32, all: &mut [u32]) -> u32 {
    all[0] = size;
    let mut kept = vec![size];
    let mut pair = Pair { a: 1, b: 2 };
    let (mut first, second) = (kept.len(), pair.a == 1);
    for mut index in 0..first { drop(index); }
    let other = Pair { a: pair.b, b: 1 };
    match kept.iter().next() { Some(mut it) if second => *it, _ => other.a + other.b }
}
fn main() { go(1, &mut [1]); }
END
    finds un$file \
        "un$file:2:11 warning: variable \`size\` doesn't need to be \`mut\` [unused_mut]" \
        "un$file:4:13 warning: variable \`kept\` doesn't need to be \`mut\` [unused_mut]" \
        "un$file:5:13 warning: variable \`pair\` doesn't need to be \`mut\` [unused_mut]" \
        "un$file:6:14 warning: variable \`first\` doesn't need to be \`mut\` [unused_mut]" \
        "un$file:7:13 warning: variable \`index\` doesn't need to be \`mut\` [unused_mut]" \
        "un$file:9:41 warning: variable \`it\` doesn't need to be \`mut\` [unused_mut]"
done

# What a pin borrows has to be `mut`.
cat > pinned.rt <<'END'
struct Site { plot: u32 }
fn tick(it: &pin mut u32, other: &&pin mut u32) { drop((it, other)); }
fn go(mut clock: u32, mut site: Site) {
    drop(&pin mut clock);
    let plot = &pin mut site.plot;
    drop(plot);
}
fn main() { drop(tick); go(1, Site { plot: 1 }); }
END
finds pinned.rt

for file in results.rs results.rt; do
    cat > $file <<'END'
use files::{save, sync as flush};
mod files {
    pub fn save(at: u32) -> Result<(), u32> { Err(at) }
    pub fn sync() -> std::io::Result<()> { Ok(()) }
    pub async fn wait() -> Result<(), u32> { Ok(()) }
    #[must_use]
    pub fn size() -> u32 { 1 }
    pub fn plain() -> u32 { super::save(1); 1 }
}
struct Disk;
impl Disk {
    fn write(&self) -> Result<(), u32> { Ok(()) }
    fn open() -> Result<(), u32> { Ok(()) }
    fn all(&self) -> Result<(), u32> {
        self.write();
        Self::open();
        let _ = self.write();
        self.write()?;
        self.write().ok();
        self.write()
    }
}
struct Other;
impl Other { fn write(&self) {} fn all(&self) { self.write(); } }
fn hidden(save: fn(u32)) { save(1); }
fn inner() {
    fn save(_at: u32) {}
    save(1);
}
fn main() {
    save(1);
    flush();
    files::size();
    { crate::files::save(2); }
    files::plain();
    if save(1).is_ok() {}
    drop((Disk.all(), files::wait(), hidden, inner));
    Other.all();
    let _ = files::size();
}
END
    finds $file \
        "$file:8:36 warning: unused \`Result\` of \`save\`, which may be an error: handle it, or write \`let _ = ..\` [unused_must_use]" \
        "$file:15:14 warning: unused \`Result\` of \`write\`, which may be an error: handle it, or write \`let _ = ..\` [unused_must_use]" \
        "$file:16:15 warning: unused \`Result\` of \`open\`, which may be an error: handle it, or write \`let _ = ..\` [unused_must_use]" \
        "$file:31:5 warning: unused \`Result\` of \`save\`, which may be an error: handle it, or write \`let _ = ..\` [unused_must_use]" \
        "$file:32:5 warning: unused \`Result\` of \`flush\`, which may be an error: handle it, or write \`let _ = ..\` [unused_must_use]" \
        "$file:33:12 warning: unused result of \`size\`, which is \`#[must_use]\`: use it, or write \`let _ = ..\` [unused_must_use]" \
        "$file:34:21 warning: unused \`Result\` of \`save\`, which may be an error: handle it, or write \`let _ = ..\` [unused_must_use]"
done

# In other crates too, by the sources that the step gets, and by the type of a result. Behind each `^` is what
# rustc 1.97.1 says there. Of the other lines it only warns of the macro's.
mkdir -p crates
cat > crates/files.rs <<'END'
pub use crate::inner::open;
pub use inner::*;
mod inner {
    pub fn open() -> Result<(), u32> { Ok(()) }
    #[must_use = "it is only a number"]
    pub fn size() -> u32 { 1 }
    #[must_use = "it unlocks at once"]
    pub struct Lock;
    pub type Alias = Lock;
    pub struct Plain;
    impl Lock {
        pub fn new() -> Self { Lock }
        #[must_use] pub fn count() -> u32 { 1 }
        pub fn check() -> Plain { Plain }
    }
    #[must_use] pub enum Answer { Yes }
}
pub fn lock() -> Lock { Lock }
pub fn alias() -> Alias { Lock }
pub fn boxed() -> Box<Lock> { Box::new(Lock) }
pub fn maybe() -> Option<Lock> { None }
pub fn plain() -> Plain { Plain }
pub fn generic<Lock>(it: Lock) -> Lock { it }
pub fn answer() -> Answer { Answer::Yes }
END
cat > crates.rs <<'END'
use files::{lock as take, Lock, size};
use files as f;
#[must_use] struct Own;
fn own() -> Own { Own }
fn hidden(size: fn()) { size(); }
fn inner() { use files::plain as lock; lock(); }
fn main() {
    files::open();
    //     ^ unused `Result` that must be used
    size();
//  ^ unused return value of `files::size` that must be used; note: it is only a number
    take();
//  ^ unused `Lock` that must be used; note: it unlocks at once
    f::alias();
    // ^ unused `Lock` that must be used
    files::boxed();
    //     ^ unused boxed `Lock` that must be used
    f::answer();
    // ^ unused `Answer` that must be used
    Lock::new();
    //    ^ unused `Lock` that must be used
    Lock::count();
    //    ^ unused return value of `Lock::count` that must be used
    own();
//  ^ unused `Own` that must be used
    #[warn(unused_must_use)] size();
    //                       ^ unused return value of `files::size` that must be used
    let _ = size();
    let _it = f::lock();
    #[allow(unused_must_use)] size();
    match 1 { 1 => drop(size()), _ => panic!() }
    f::maybe(); f::plain(); f::generic(1); Lock::check();
    #[cfg(any())] { size(); }
    println!("{}", size());
    macro_rules! call { ($it:expr) => { $it } }
    call!(size());
    unknown::size();
    drop((hidden, inner));
}
END
below=(files=crates/files.rs)
marked crates.rs unused_must_use
grep -qF 'unused result of `size`, which is `#[must_use]` (it is only a number): use it, or write `let _ = ..`' printed
grep -qF 'unused `Lock` of `take`, which is `#[must_use]` (it unlocks at once): use it, or write `let _ = ..`' printed
grep -qF 'unused `Result` of `open`, which may be an error: handle it, or write `let _ = ..`' printed

# Without the source, nothing is known of the crate.
below=()
lint crates.rs
[[ $(grep -c 'unused_must_use' printed) = 1 ]]
grep -qF 'unused `Own` of `own`' printed
! "$rattle" lint --crate-name app --output app.lints crates.rs crates/files.rs 2> printed
grep -qF 'expected NAME=PATH' printed

# Behind each `^` is what leaves. rustc 1.97.1 warns at the same places, of an "unreachable statement" or an
# "unreachable expression".
cat > unreachable.rs <<'END'
use std::process::{self, exit};
fn ends() -> ! { loop {} }
fn main() {
    drop((returns, blocks, branches, matches, loops, labels, calls, nested, macros, allowed, hidden, last));
}
fn returns() -> u32 { return 1; 2 }
//                              ^ return
fn blocks() -> u32 { unsafe { return 1; } 2 }
//                                        ^ return
fn branches(it: bool) -> u32 { if it { return 1; } else { return 2; } 3 }
//                                                                    ^ if
fn matches(it: u32) -> u32 { match it { 0 => return 1, _ => panic!() } 3 }
//                                                                     ^ match
fn loops() { loop { if true { continue; } } ends(); }
//                                          ^ loop
fn labels() { 'a: loop { loop { break; } loop { continue 'a; } } ends(); }
//                                                               ^ loop
fn calls(it: u32) {
    if it == 0 { ends(); drop(1); }
    //                   ^ ends
    if it == 1 { exit(1); drop(1); }
    //                    ^ exit
    if it == 2 { process::abort(); drop(1); }
    //                             ^ abort
    std::process::exit(1);
    drop(1);
//  ^ exit
    drop(2);
}
fn nested() { let _it = || { return; drop(1); }; { return; drop(1); } drop(2); }
//                                   ^ return              ^ return
fn macros(it: u32) {
    if it == 0 { panic!("no"); drop(1); }
    //                         ^ panic!
    if it == 1 { todo!(); drop(1); }
    //                    ^ todo!
    if it == 2 { unreachable!(); drop(1); }
    //                           ^ unreachable!
    if it == 3 { unimplemented!(); let _it = 1; }
    //                             ^ unimplemented!
}
#[allow(unreachable_code)]
fn allowed() { return; drop(1); }
fn hidden() { fn ends() {} let exit = |_: u32| {}; ends(); exit(1); drop(1); }
fn last() -> u32 { return 1; }
END
marked unreachable.rs unreachable_code
grep -qF 'unreachable code: nothing runs after the `return` on line 6, so remove one of the two' printed
grep -qF 'unreachable code: nothing runs after the `panic!` on line' printed

# None of these always leaves, or nothing that runs comes after it.
cat > reachable.rs <<'END'
macro_rules! panic { ($it:expr) => { drop($it) } }
macro_rules! out { () => { break } }
fn main() -> () {
    drop((items, breaks, labeled, waits, own_macro, macro_breaks, conditions, may, closures, empty));
}
fn items() { return; fn inner() {} use std::fs; const IT: u32 = 1; }
fn breaks() -> u32 { let it = loop { break 1; }; it }
fn labeled() -> u32 { let it = 'a: { if true { break 'a 1; } return 2; }; it }
fn waits() { while true {} for _ in 0..3 { return; } while let Some(_) = Some(1) { return; } drop(1); }
fn own_macro() { panic!(1); drop(1); }
fn macro_breaks() { loop { out!(); } drop(1); }
fn conditions() { return; #[cfg(any())] drop(1); }
fn may(it: u32) { if it == 1 { return; } match it { 0 => {} _ => return } let Some(_) = Some(1) else { return; }; drop(1); }
fn closures() { let it = || { return; }; it(); async { return; }; drop(1); }
fn empty() { return;; }
END
marked reachable.rs unreachable_code

# A name that no crate here has is `std`'s, also behind a `*` import that leads to another crate through an own module.
printf 'pub struct Kept;\n' > crates/lower.rs
cat > behind.rs <<'END'
mod above { pub use lower as it; }
mod ends { use crate::above::it::*; fn help() {} fn all() { std::process::exit(0); help(); } }
//                                                                                 ^
END
below=(lower=crates/lower.rs)
marked behind.rs unreachable_code
below=()

# In a `.rt` file a proof may come after it.
cat > proof.rt <<'END'
pub fn one() -> u32
    ensures { result ≡ 1 }
{
    return 1;
    prove! { tt };
}
pub fn two() -> u32 {
    return 2;
    3
//  ^ return
}
END
marked proof.rt unreachable_code

# In the crate and in one below. rustc 1.97.1 warns at the same places, of a "use of deprecated function `old`", with
# the note behind a colon.
cat > crates/past.rs <<'END'
#[deprecated(since = "1.2.0", note = "use `new`")]
pub fn old() {}
pub fn new() {}
#[deprecated]
pub struct Past;
#[deprecated = "it moved"]
pub mod gone { pub fn inside() {} }
pub enum Kind { #[deprecated(note = "use `B`")] A, B }
#[deprecated(since = "99.0.0", note = "one day")]
pub fn later() {}
END
cat > deprecated.rs <<'END'
use past::{old, new, Kind};
//         ^ function
use past::Past as It;
//        ^ struct
#[deprecated(note = "use `fresh`")]
const LIMIT: u32 = 1;
#[deprecated] trait Shape { fn go(&self) {} }
impl Shape for Own {}
//   ^ trait
struct Own { limit: u32 }
impl Own {
    #[deprecated(note = "use `b`")]
    fn a(&self) { self.a(); }
    fn b(&self) { self.a(); Self::a(self); Own::a(self); }
    //                 ^          ^             ^
}
#[deprecated] macro_rules! call { () => { 1 } }
#[deprecated]
mod sunk {
    pub fn x() { self::x(); super::sunk::x(); past::old() }
    //                                              ^ function
}
fn takes(it: It) -> Vec<It> { vec![it] }
//           ^          ^
fn main() {
    old(); past::old(); new();
//  ^            ^
    past::gone::inside();
    //          ^ function
    past::later();
    //    ^ function
    match Kind::B { Kind::A => {} Kind::B => {} }
    //                    ^ variant
    let limit = LIMIT + call!();
    //          ^       ^
    sunk::x();
    //    ^ function
    let later = old;
    //          ^ function
    println!("{:?}", old());
    //               ^ function
    #[allow(deprecated)] old();
    #[cfg(any())] old();
    #[cfg(any())] { old(); }
    let own = Own { limit }; own.b(); later();
    drop((takes, hidden, parameter, inner, generic::<u32>, quiet, "old()", own.limit));
}
#[allow(deprecated)] fn quiet() { old() }
fn hidden() { let old = || {}; old(); let own = Own { limit: 1 }; own.b(); }
fn parameter(old: fn()) { old(); }
fn inner() { fn old() {} old(); }
fn generic<It>(it: It) -> It { it }
END
below=(past=crates/past.rs)
marked deprecated.rs deprecated
grep -qF 'warning: function `old` is deprecated: use `new` [deprecated]' printed
grep -qF 'warning: struct `Past` is deprecated [deprecated]' printed
grep -qF 'warning: function `inside` is deprecated: it moved [deprecated]' printed
grep -qF 'warning: variant `A` is deprecated: use `B` [deprecated]' printed
below=()

# A method that rustc and the library read differently: the warning is at the `impl`, if the crate has a call `.name(`, or
# if the trait is `pub`. rustc runs `std`'s `String::as_mut_str`, which the library lacks; the library runs its own
# `Box::as_ref`, which `std` has only as a trait's. `Vec::try_push` and `File::close`, which `std` lacks, give way to a
# trait that fits, and the warning says only that a call may differ. A path call is the same in both, a type of the
# crate's own named `Vec` is no `std` type, and `allow` silences it.
for file in std_names.rs std_names.rt; do
    cat > $file <<'END'
use std::fs::File;
trait Push { fn try_push(&mut self, value: u8); }
impl Push for Vec<u8> { fn try_push(&mut self, _value: u8) {} }
//                         ^
trait Edit { fn as_mut_str(&mut self); }
impl Edit for String { fn as_mut_str(&mut self) {} }
pub trait Open { fn close(&mut self); }
impl Open for File { fn close(&mut self) {} }
//                      ^
struct Outer;
struct Inner(Outer);
impl AsRef<Outer> for Box<Inner> { fn as_ref(&self) -> &Outer { &self.0 } }
//                                    ^
mod own { pub struct Vec; impl super::Push for Vec { fn try_push(&mut self, _value: u8) {} } }
#[allow(std_name_collision)]
impl Push for Vec<u16> { fn try_push(&mut self, _value: u8) {} }
fn main() {
    let mut v: Vec<u8> = Vec::new();
    v.try_push(1);
    Edit::as_mut_str(&mut String::new());
    let b = Box::new(Inner(Outer));
    let _o: &Outer = b.as_ref();
}
END
    marked $file std_name_collision
    grep -qF 'warning: the library'"'"'s `Vec` has a method `try_push` of its own, which Rust'"'"'s `std` lacks' printed
    grep -qF 'nobody here calls it that way, but its trait is `pub`, so another crate may' printed
    grep -qF 'which Rust has only as `AsRef::as_ref`' printed
    [[ $(grep -c '\[std_name_collision\]' printed) == 3 ]]
done

# The same word in an attribute or in a clause is no use.
cat > words.rt <<'END'
#[deprecated] pub fn old() {}
#[uses(old)] pub struct Own;
pub fn one() -> u32
    ensures { result ≡ old }
{
    prove! { old };
    1
}
END
finds words.rt

# `unused` doesn't stand for it, and a `deny` fails the step.
cat > strict.rs <<'END'
#![allow(unused)]
#[deprecated] fn old() {}
#[deny(deprecated)] fn main() { old(); }
fn other() { old(); }
END
fails strict.rs \
    'strict.rs:3:33 error: function `old` is deprecated [deprecated]' \
    'strict.rs:4:14 warning: function `old` is deprecated [deprecated]'

# rustc 1.97.1 warns at the same places: "this lint expectation is unfulfilled".
cat > expected.rs <<'END'
#[expect(unused_imports)] use std::rc::Rc;
#[expect(unused_imports)] use std::rc::Weak;
//       ^
#[expect(unused_variables)] fn unused(it: u32) {}
#[expect(unused_variables)] fn used(it: u32) { println!("{it}"); }
//       ^
#[expect(unused_variables)] fn read(it: u32) -> u32 { let all = it + 1; all }
//       ^
#[expect(unused_mut, unused_variables)] fn both() { let it = 1; }
//       ^
#[expect(unused_mut)] fn changed(it: &mut u32) { *it = 1; }
//       ^
#[expect(unused_must_use)] fn handled() { let _ = may_fail(); helper(); }
//       ^
#[expect(unused_must_use)] fn unhandled() { may_fail(); }
#[expect(unreachable_code)] fn runs() { helper(); helper(); }
//       ^
#[expect(unreachable_code)] fn never_runs() { return; helper(); }
#[expect(deprecated)] fn new_one() { helper(); }
//       ^
#[expect(deprecated)] fn old_one() { old(); }
#[expect(dead_code)] fn helper() {}
//       ^
#[expect(dead_code)] fn dead() {}
#[expect(unused_variables)] mod inner { #[allow(unused_variables)] pub fn it(it: u32) {} }
//       ^
#[expect(unused_variables)] #[expect(unused_variables)] fn twice(it: u32) {}
//       ^
#[expect(unused_mut)] #[allow(unused_mut)] fn outdone() { let mut it = 1; drop(it); }
//       ^
#[deprecated] fn old() {}
fn may_fail() -> Result<(), u32> { Ok(()) }
fn main() {
    let weak: Weak<u32> = Weak::new();
    #[expect(unused_variables)] let one = 1;
    #[expect(unused_variables)] let two = 1;
    //       ^
    unused(two); used(1); read(1); both(); handled(); unhandled(); runs(); never_runs();
    new_one(); old_one(); inner::it(1); twice(1); drop(weak);
    changed(&mut 1); outdone();
}
END
marked expected.rs unfulfilled_lint_expectations
grep -qF 'nothing here gives the warning `unused_mut`, so take it out of the `#[expect(..)]`' printed

# rustc finds something there that these lints don't, or it isn't sure, or nobody asked.
cat > silent.rs <<'END'
#![allow(unused_mut)]
#![expect(unused)]
macro_rules! make { () => { let mut it = 1; drop(it); } }
#[expect(unused_variables)] fn shadowed(it: u32) { let it = 1; drop(it); }
#[expect(unused_variables)] fn assigned() { let it; it = 1; }
#[expect(unused_variables)] fn in_a_string(it: u32) { println!("it"); }
#[expect(unused_variables)] fn field(x: u32) { let it = Point { x: 1 }; drop(it.x); }
#[expect(unused_must_use)] fn method() { "a".len(); }
#[expect(unused_must_use)] fn operator() { 1 + 1; }
#[expect(deprecated)] fn elsewhere() { "a".trim_left(); }
#[expect(unused_mut)] fn may_change() { let mut it = vec![1]; it.first(); }
#[expect(dead_code)] struct Point { x: u32 }
#[expect(dead_code)] fn circle() { back() }
#[expect(dead_code)] fn back() { circle() }
#[expect(unused_mut)] fn of_a_macro() { make!(); }
#[expect(clippy::all)] fn of_another_tool() {}
#[expect(non_ascii_idents)] fn of_another_lint() {}
#[cfg(any())] #[expect(unused_mut)] fn gone() {}
#[cfg(any())] mod left_out { fn it() { #![expect(unused_mut)] } }
#[cfg_attr(all(), expect(unused_mut))] fn conditional() {}
#[allow(unfulfilled_lint_expectations)] #[expect(unused_mut)] fn allowed() {}
fn main() {}
END
marked silent.rs unfulfilled_lint_expectations

# What sets a lint in code that a condition leaves out is no setting of the file.
printf '#[cfg(any())]\nfn gone() { #![allow(unused_variables)] }\nfn main() { let it = 1; }\n' > left_out.rs
finds left_out.rs 'left_out.rs:3:17 warning: unused variable: `it` [unused_variables]'

printf '#![deny(unfulfilled_lint_expectations)]\n#[expect(unused_mut)]\nfn main() {}\n' > expects.rs
fails expects.rs \
    'expects.rs:2:10 error: nothing here gives the warning `unused_mut`, so take it out of the `#[expect(..)]` [unfulfilled_lint_expectations]'

# Names in another case than Rust's style gives them. rustc 1.101.0 warns at the same places, in the words behind each `^`:
# "function `CheckSize` should have a snake case name". Where it says more, a comment tells what.
for file in snake.rs snake.rt; do
    cat > $file <<'END'
#![allow(unused, non_camel_case_types, non_upper_case_globals)]
fn CheckSize(NewSize: u64) -> bool { NewSize <= 1 }
// ^ function
//           ^ variable
fn two__lines() {}
// ^ function
fn _Leading() {}
// ^ function
fn __fine__() {} fn size_2b() {} fn r#type() {}
// Another language knows the name only if both are there.
#[no_mangle] pub extern "C" fn WinMain(BadName: u32) {}
//                                     ^ variable
#[unsafe(no_mangle)] pub extern "C" fn WinProc() {}
#[no_mangle] pub fn RustAbi() {}
//                  ^ function
#[no_mangle] pub extern "Rust" fn NamedAbi() {}
//                                ^ function
#[no_mangle] pub extern r"Rust" fn RawAbi() {}
//                                 ^ function
#[no_mangle] pub extern r"C" fn RawForeign() {}
extern "C" fn Callback() {}
//            ^ function
#[export_name = "exported"] extern "C" fn Renamed() {}
//                                        ^ function
extern "C" { fn GetLastError(Code: u32) -> u32; static ErrorMode: u32; }
struct Header { ContentLength: u64, _Kept: u32, size: u32 }
//              ^ structure field   ^ structure field
#[repr(C)] struct Point { PosX: u32 }
//                        ^ structure field
enum Event { Key { KeyCode: u32 }, Other(u32) }
//                 ^ structure field
trait Shape { fn GetArea(&self, ScaleBy: u32); fn Draw(&self) {} }
//               ^ trait method ^ variable        ^ trait method
// Only the trait is warned about, but the parameters are the impl's own.
impl Shape for Header { fn GetArea(&self, By: u32) {} fn Draw(&self) { let InDraw = 1; } }
//                                        ^ variable                       ^ variable
impl Header { fn GetSize(&self) {} #[no_mangle] extern "C" fn HeaderFree() {} }
//               ^ method
mod HttpParts { pub fn parse() {} }
//  ^ module
fn lifetimes<'Long, 'short>(a: &'Long u32) {}
//           ^ lifetime
struct Borrowed<'Buf>(&'Buf u32); impl<'Buf> Borrowed<'Buf> {}
//              ^ lifetime             ^ lifetime
struct Unit; enum Kind { One, Two } const LIMIT: u32 = 3;
mod more { pub const LAST: u32 = 9; pub struct Mark; }
use more::{LAST, Mark as Sign};
fn patterns(at: (u32, u32), (First, b): (u32, u32), mut Count: u32, Header { ContentLength: Len, .. }: Header) {
//                           ^ variable                 ^ variable                          ^ variable
    let (OkSoFar, _Unused) = at;
    //   ^ variable
    //            ^ variable
    // A field's own name is the struct's choice.
    fn repeats(Header { ContentLength, ref _Kept, .. }: Header) {}
    let Header { ContentLength, .. } = new();
    let Header { ref ContentLength, _Kept: mut KeptHere, .. } = new();
    //                                         ^ variable
    match at.0 { LIMIT | LAST => {} self::LIMIT => {} Whole @ 7 => {} Other => {} }
    //                                                ^ variable      ^ variable
    match at { (Either, 1) | (1, Either) => {} _ => {} }
    //          ^ variable       ^ variable
    match (Some(Unit), Mark2) { (None, _) => {} (Some(Unit), Sign) => {} }
    let add = |ByHowMuch: u32| ByHowMuch;
    //         ^ variable
    for Index in 0..3 { if let Some(Found) = Some(1) {} }
    //  ^ variable                  ^ variable
    fn Inner(ItsOwn: u32) { let Deep = 1; fn Deeper() {} }
    // ^ function
    //       ^ variable         ^ variable   ^ function
    struct Local { FieldName: u32 }
    //             ^ structure field
}
use more::Mark as Mark2;
fn globs(kind: Kind) { use Kind::*; match kind { One => {} Two => {} } }
async fn waits(HowLong: u32) {}
//             ^ variable
#[allow(non_snake_case)] fn Allowed(AlsoThis: u32) { let AndThis = 1; }
#[allow(nonstandard_style)] fn ByItsGroup() {}
#[allow(bad_style)] fn ByItsOldGroup() {}
#[allow(non_snake_case)] mod Quiet { fn AlsoQuiet() {} }
#[warn(unused)] #[allow(unused)] fn NotOfUnused() {}
//                                  ^ function
fn parts(#[allow(non_snake_case)] One: u32, Two: u32) { #[allow(non_snake_case)] let Three = 1; }
//                                          ^ variable
fn new() -> Header { loop {} }
END
    marked $file non_snake_case
    grep -qF 'warning: function `CheckSize` should have a snake case name [non_snake_case]' printed
    for sort in variable 'structure field' method 'trait method' module lifetime; do
        grep -q "^warning: $sort \`['A-Za-z_]*\` should have a snake case name \[non_snake_case\]" printed
    done
done

# Only a `.rs` file may leave code out.
printf '#[cfg(any())]\nfn LeftOut() {}\nfn main() {}\n' > no_name.rs
finds no_name.rs

for file in camel.rs camel.rt; do
    cat > $file <<'END'
#![allow(unused, non_snake_case, non_upper_case_globals)]
struct http_header; struct Http_Header; struct Tail_1; struct lower; struct _private;
//     ^ type              ^ type              ^ type         ^ type        ^ type
struct HTTPHeader; struct X86_64; struct _Kept; struct Kept_; struct _1a; struct A; struct V1__2;
//                                                                                         ^ type
struct X86_x64; struct Mode2_On; struct r#type;
//     ^ type          ^ type           ^ type
// C's own names, but only the type's.
#[repr(C)] struct stat_buf { size: u32 }
#[repr(C, align(8))] struct stat_buf64<size_type> { size: size_type }
//                                     ^ type parameter
#[repr(C)] enum c_mode { c_read, Write }
//                       ^ variant
#[repr(transparent)] struct wrapped(u32);
//                          ^ type
#[repr(u8)] enum small { Good }
//               ^ type
type size_alias = u32;
//   ^ type
trait can_draw { type pen_type; fn with<with_pen>(&self); }
//    ^ trait         ^ associated type ^ type parameter
impl can_draw for X86_64 { type pen_type = u32; fn with<its_pen>(&self) {} }
//                                                      ^ type parameter
enum Event { key_down, Mouse_Up, V1_2 }
//           ^ variant ^ variant
fn generic<item_type, T, const N: u32>(a: item_type) {}
//         ^ type parameter
struct Of<T>(T); impl<of_what> Of<of_what> {}
//                    ^ type parameter
fn body() { struct in_body; enum Inner { in_enum } #[repr(C)] struct c_type { a: u32 } }
//                 ^ type                ^ variant
#[allow(non_camel_case_types)] enum allowed { also_this }
#[allow(nonstandard_style)] mod quiet { struct by_its_group; }
enum Parts { #[allow(non_camel_case_types)] one, two }
//                                               ^ variant
END
    marked $file non_camel_case_types
    grep -qF 'warning: type `http_header` should have an upper camel case name [non_camel_case_types]' printed
    for sort in trait 'associated type' variant 'type parameter'; do
        grep -q "^warning: $sort \`[A-Za-z_]*\` should have an upper camel case name \[non_camel_case_types\]" printed
    done
done

for file in upper.rs upper.rt; do
    cat > $file <<'END'
#![allow(unused, non_snake_case, non_camel_case_types)]
const maxSize: u32 = 1; const Limit: u32 = 2; const _kept: u32 = 3; const WITH_2b: u32 = 4; const r#mod: u32 = 5;
//    ^ constant              ^ constant            ^ constant            ^ constant              ^ constant
const MAX__SIZE: u32 = 1; const _: u32 = 2; const _LAST_2: u32 = 3;
static counter: u32 = 1; static mut total: u32 = 1;
//     ^ static variable            ^ static variable
#[no_mangle] static environ: u32 = 1;
#[unsafe(no_mangle)] pub static optarg: u32 = 1;
#[export_name = "renamed"] static by_another: u32 = 1;
//                                ^ static variable
extern "C" { static errno: u32; }
struct Own;
trait Sized2 { const size: u32; const with_default: u32 = 1; }
//                   ^ associated constant
//                                    ^ associated constant
impl Sized2 for Own { const size: u32 = 1; }
impl Own { const inherent: u32 = 1; }
//               ^ associated constant
fn generic<const count: usize, const N: usize>() {}
//               ^ const parameter
mod other { pub const from_other: u32 = 5; }
//                    ^ constant
use other::from_other;
fn patterns(at: (u32, u32)) {
    match at.0 { maxSize => {} other::from_other => {} from_other => {} counted => {} }
    //           ^ constant in pattern                 ^ constant in pattern
    if let (maxSize, 1) = at {}
    //      ^ constant in pattern
    const inBody: u32 = 1; static alsoInBody: u32 = 1;
    //    ^ constant              ^ static variable
}
#[allow(non_upper_case_globals)] const allowed: u32 = 1;
#[allow(nonstandard_style)] mod quiet { const by_its_group: u32 = 1; }
END
    marked $file non_upper_case_globals
    grep -qF 'warning: constant `maxSize` should have an upper case name [non_upper_case_globals]' printed
done

# Here rustc warns too, of each name with `Seen` in it and of the crate's, were it `App`. The step doesn't look into what a
# macro is given or writes, a constant's value, a `for<'a>` or a pointer's type, and it isn't told whether the crate is a
# library. Of the others it isn't sure that they are variables: a macro or another crate's `*` may have brought in a constant.
cat > unseen.rs <<'END'
#![allow(unused)]
macro_rules! make { ($name:ident) => { fn $name() {} fn InMacroSeen() {} const LIMIT: u32 = 1; } }
make!(GivenSeen);
const VALUE: u32 = { let InValueSeen = 1; InValueSeen };
fn pointers(a: fn(InPointerSeen: u32), b: for<'InForSeen> fn(&'InForSeen u32)) {}
fn unsure(it: u32) { match it { LIMIT => {} OtherSeen => {} } }
fn plain(ParameterSeen: u32) { let LetSeen = 1; }
END
finds unseen.rs
cat > glob.rs <<'END'
#![allow(unused)]
use std::f64::consts::*;
fn unsure(it: f64) -> bool { match it { PI => true, OtherSeen => false } }
fn plain(ParameterSeen: u32) { let LetSeen = 1; }
END
finds glob.rs
cat > in_body.rs <<'END'
#![allow(unused)]
macro_rules! make { () => { const LIMIT: u32 = 1; } }
fn unsure(it: u32) { make!(); match it { LIMIT => {} _ => {} } }
mod more { pub mod deeper { pub struct Mark; } pub const LAST: u32 = 9; }
fn by_a_star(it: u32) { use crate::more::{deeper::{Mark}, *}; match it { LAST => {} _ => {} } }
END
finds in_body.rs
# But what `thread_local!` makes is known, and not every `*` is an import's.
cat > local.rs <<'END'
#![allow(unused)]
thread_local! { static COUNT: u32 = 1; }
std::thread_local! { static COUNT2: u32 = 1; }
fn sure(it: &mut u32) { use std::fmt; *it = 1; let OkSoFar = 1; }
//                                                 ^
fn sure2(it: &u32) -> impl Copy + use<> { let all = *it * 2; let OkSoFar = all; OkSoFar }
//                                                               ^
END
marked local.rs non_snake_case
# Another macro may have its name.
cat > own_locals.rs <<'END'
#![allow(unused)]
macro_rules! thread_local { () => { const LIMIT: u32 = 1; } }
thread_local!();
fn own(it: u32) { match it { LIMIT => {} _ => {} } }
END
finds own_locals.rs
cat > renamed_locals.rs <<'END'
#![allow(unused)]
mod inner { macro_rules! limit { () => { const LIMIT: u32 = 1; } } pub(crate) use limit; }
use inner::limit as thread_local;
thread_local!();
fn renamed(it: u32) { match it { LIMIT => {} _ => {} } }
END
finds renamed_locals.rs
printf '#[macro_export] macro_rules! thread_local { () => { const LIMIT: u32 = 1; } }\n' > crates/locals_below.rs
cat > other_locals.rs <<'END'
#![allow(unused)]
#[macro_use] extern crate locals_below;
thread_local!();
fn of_another(it: u32) { match it { LIMIT => {} _ => {} } }
END
below=(locals_below=crates/locals_below.rs)
finds other_locals.rs
below=()
# A macro of another crate may have written what a `*` brings in from there. What one of an own module does is known.
printf 'pub mod inner { macro_rules! make { () => { pub const LIMIT: u32 = 1; } } make!(); }\n' > crates/writes.rs
cat > star.rs <<'END'
#![allow(unused)]
mod above { pub use writes::inner; }
mod through { use crate::above::inner::*; fn unsure(it: u32) { match it { LIMIT => {} _ => {} } } }
mod own { pub const LIMIT: u32 = 1; }
mod sure { use crate::own::*; fn sure(it: u32) { match it { LIMIT => {} Other => {} } } }
END
below=(writes=crates/writes.rs)
finds star.rs 'star.rs:5:73 warning: variable `Other` should have a snake case name [non_snake_case]'
below=()

# A module sees what its parent imports, by a `*` or by name, and the variants of an enum of its own.
cat > parents.rs <<'END'
mod by_star { use writes::inner::*; mod it { use super::*; fn unsure(it: u32) { match it { LIMIT => {} _ => {} } } } }
mod by_name {
    use std::f64::consts::PI;
    mod it { use super::*; fn sure(it: f64) { match it { PI => {} Name => {} } } }
//                                                                ^
}
mod of_enum {
    pub enum Kind { One, Two }
    use self::Kind::*;
    fn sure(it: Kind) { match it { One => {} Two => {} } let Variant = 1; }
//                                                           ^
}
END
below=(writes=crates/writes.rs)
marked parents.rs non_snake_case
below=()

# A function's own constant is none of its module's.
cat > own.rs <<'END'
fn main() { const LIMIT: u32 = 1; match 1u32 { LIMIT => {} Name => {} } }
//                                                         ^
END
marked own.rs non_snake_case

# A module or an enum may have a raw name.
cat > raw.rs <<'END'
mod r#type { pub const LOUD: u32 = 1; fn a(it: u32) { match it { Other => {} } } }
//                                                               ^
mod b { use crate::r#type::*; fn b(it: u32) { match it { LOUD => {} _ => {} } } }
#[allow(non_camel_case_types)] enum r#enum { One, Two }
mod c { use crate::r#enum::*; fn c(it: crate::r#enum) { match it { One => {} Name => {} } } }
//                                                                           ^
END
marked raw.rs non_snake_case

# What such a module has is found from outside, and what is outside from in it. A function may share its name.
cat > raws.rs <<'END'
mod k { pub const LOUD: u32 = 1; }
mod r#type { mod k {} use crate::k::*; fn a(it: u32) { match it { LOUD => {} _ => {} } } }
mod r#fn { pub mod inner { pub const WIDE: u32 = 2; } }
fn r#fn() {}
mod b { use crate::r#fn::*; fn b(it: u32) { match it { Other => {} } } }
//                                                     ^
mod c { use crate::r#fn::inner::*; fn c(it: u32) { match it { WIDE => {} Other => {} } } }
//                                                                       ^
END
marked raws.rs non_snake_case

# The usual prelude of a crate's own, with what a `*` brings in from `std`.
cat > prelude.rs <<'END'
mod prelude { pub use std::cmp::Ordering::*; }
mod s { use crate::prelude::*; pub fn f(a: std::cmp::Ordering) -> u8 { match a { Less => 0, Equal => 1, Greater => 2 } } }
fn main() { s::f(std::cmp::Ordering::Less); }
END
finds prelude.rs

# Modules that import each other have many ways to each name, and a name that comes from a sibling is a constant all the same.
{
    echo '#![allow(unused)]'
    for number in {0..7}; do
        echo "pub use child$number::*;"
        echo "mod child$number { use super::*; pub const LAST$number: u32 = $number;" \
            "fn f(it: u32) { match it { LAST$(((number + 1) % 8)) => {} Other$number => {} } } }"
    done
} > siblings.rs
others=()
for number in {0..7}; do
    others+=("siblings.rs:$((number * 2 + 3)):93 warning: variable \`Other$number\` should have a snake case name [non_snake_case]")
done
finds siblings.rs "${others[@]}"

# The warning is for the crate's own code, and not for a crate below it. A `deny` makes it an error, also by the group, which
# `unused` has no part in.
printf 'pub fn BadName() {}\npub struct bad_type;\npub const limit: u32 = 1;\n' > crates/styled.rs
printf '#![allow(unused)]\nuse styled::{BadName, bad_type};\nfn main() { BadName(); let _it: bad_type = bad_type; }\n' > above.rs
below=(styled=crates/styled.rs)
finds above.rs
below=()
cat > style.rs <<'END'
#![allow(dead_code)]
#![deny(nonstandard_style)]
fn Denied() {}
#[warn(non_upper_case_globals)] const warned: u32 = 1;
struct denied;
#[allow(unused)] fn NotUnused() {}
#[forbid(non_snake_case)] mod strict { fn NoWayOut() {} }
END
fails style.rs \
    'style.rs:3:4 error: function `Denied` should have a snake case name [non_snake_case]' \
    'style.rs:4:39 warning: constant `warned` should have an upper case name [non_upper_case_globals]' \
    'style.rs:5:8 error: type `denied` should have an upper camel case name [non_camel_case_types]' \
    'style.rs:6:21 error: function `NotUnused` should have a snake case name [non_snake_case]' \
    'style.rs:7:43 error: function `NoWayOut` should have a snake case name [non_snake_case]'
printf '#![deny(warnings)]\npub fn Main() {}\n' > styled.rs
fails styled.rs 'styled.rs:2:8 error: function `Main` should have a snake case name [non_snake_case]'

# rustc 1.101.0 warns at the same places: "this lint expectation is unfulfilled".
cat > expected_style.rs <<'END'
#![allow(dead_code, unused_variables)]
#[expect(non_snake_case)] fn Fulfilled() {}
#[expect(non_snake_case)] fn plain(it: u32) -> Option<u32> { Some(it) }
//       ^
#[expect(non_camel_case_types)] enum fulfilled { One }
#[expect(non_camel_case_types)] enum Plain { One }
//       ^
#[expect(non_upper_case_globals)] static fulfilled2: u32 = 1;
#[expect(non_snake_case)] fn in_pointer(it: fn(InPointer: u32)) {}
#[expect(non_snake_case)] fn in_for(it: for<'InFor> fn(&'InFor u32)) {}
#[expect(nonstandard_style)] fn ByItsGroup() {}
#[expect(non_snake_case)] fn empty() {}
//       ^
#[expect(non_upper_case_globals)] fn empty2() {}
//       ^
#[expect(non_snake_case)] fn lower(all: &'static [char]) { let it = [{ 'A' }; 2]; { } }
//       ^
// The step doesn't see these, so it has to be silent.
#[allow(non_upper_case_globals)] const most: u32 = 3;
#[expect(non_upper_case_globals)] fn in_matches(it: u32) -> bool { matches!(it, most) }
#[expect(non_snake_case)] fn in_matches2(it: Option<u32>) -> bool { matches!(it, Some(Found) if Found > 1) }
#[expect(non_snake_case)] fn in_println() { println!("{}", { let Deep = 1; Deep }); }
#[expect(non_snake_case)] fn in_assert(all: &[u32]) { assert!(all.iter().any(|It| *It > 1)); }
#[expect(non_snake_case)] extern "C" { fn in_extern<'Long>(it: &'Long u32); }
#[expect(non_snake_case)] struct InLength { all: [u8; { let Size = 1; Size }] }
#[expect(non_snake_case)] const IN_VALUE: u32 = { let Value = 1; Value };
#[expect(non_snake_case)] fn unsure(it: f64) { use std::f64::consts::*; match it { Other => {} } }
#[expect(non_upper_case_globals)] fn of_another_crate(it: u32) { match it { styled::limit => {} limit => {} _ => {} } }
use styled::limit;
fn main() {}
END
below=(styled=crates/styled.rs)
marked expected_style.rs unfulfilled_lint_expectations
below=()
# Here the crate's name could be the one.
printf '#![dialect(Rust)]\n#![expect(non_snake_case)]\nfn main() {}\n' > whole.rt
finds whole.rt
# But one on the file's last item isn't about the whole file.
printf '#[expect(non_snake_case)] fn main() {}' > last_item.rs
finds last_item.rs \
    'last_item.rs:1:10 warning: nothing here gives the warning `non_snake_case`, so take it out of the `#[expect(..)]` [unfulfilled_lint_expectations]'

# The names of the lints, and the one for all of them.
cat > each.rs <<'END'
#[allow(unused_imports)]
use std::rc::Rc;
use std::rc::Weak;
fn may_fail() -> Result<(), u32> { Ok(()) }
#[allow(unused_mut, unused_must_use)]
fn allowed() { let mut a = 1; drop(a); may_fail(); }
#[allow(unused)]
fn all() { let mut a = 1; drop(a); may_fail(); }
#[deny(unused_must_use)]
fn main() { let mut a = 1; drop(a); may_fail(); allowed(); all() }
END
fails each.rs \
    'each.rs:3:14 warning: unused import: `std::rc::Weak` [unused_imports]' \
    'each.rs:10:21 warning: variable `a` doesn'"'"'t need to be `mut` [unused_mut]' \
    'each.rs:10:37 error: unused `Result` of `may_fail`, which may be an error: handle it, or write `let _ = ..` [unused_must_use]'

# A contract uses a name too.
cat > contract.rt <<'END'
pub fn same(number: u32, other: u32) -> u32
    ensures { result ≡ number }
{
    7
}
END
finds contract.rt 'contract.rt:1:26 warning: unused variable: `other` [unused_variables]'

cat > allowed.rs <<'END'
#![allow(dead_code)]
#[allow(unused_variables)]
fn whole(a: u32) { let b = 1; }
#[expect(unused)]
fn expected(a: u32) {}
#[cfg_attr(any(), allow(unused_variables))]
fn sometimes(a: u32) {}
#[allow(clippy::unused, reason = "unused")]
fn of_another_tool(a: u32) {}
#[doc = "allow(unused)"]
fn documented(a: u32) {}
fn parts(#[allow(unused)] a: u32, b: u32) {
    #[allow(unused_variables)]
    let c = 1;
    let d = 1;
}
#[allow(unused)]
mod inner {
    fn deep(a: u32) {}
    #[warn(unused_variables)]
    fn closer(a: u32) {}
}
fn from_inside(a: u32) { #![allow(unused_variables)] }
END
finds allowed.rs \
    'allowed.rs:9:20 warning: unused variable: `a` [unused_variables]' \
    'allowed.rs:11:15 warning: unused variable: `a` [unused_variables]' \
    'allowed.rs:12:35 warning: unused variable: `b` [unused_variables]' \
    'allowed.rs:15:9 warning: unused variable: `d` [unused_variables]' \
    'allowed.rs:21:15 warning: unused variable: `a` [unused_variables]'

# A denied lint fails the step, and a warning beside it still shows.
cat > denied.rs <<'END'
#[deny(unused_variables)]
pub fn strict(a: u32) {}
pub fn loose(a: u32) {}
#[forbid(unused_variables)]
pub mod forbidden {
    #[allow(unused_variables)]
    pub fn no_way_out(a: u32) {}
}
END
fails denied.rs \
    'denied.rs:2:15 error: unused variable: `a` [unused_variables]' \
    'denied.rs:3:14 warning: unused variable: `a` [unused_variables]' \
    'denied.rs:7:23 error: unused variable: `a` [unused_variables]'
grep -qx 'found 2 errors' printed

# It turns what would warn into an error, and nothing that is allowed.
printf '#![deny(warnings)]\n#[allow(unused)]\nfn a() {}\nfn b() {}\n' > warnings.rs
fails warnings.rs 'warnings.rs:4:4 error: function `b` is never used [dead_code]'

# A file's settings hold for the files below it, and a use in any file counts.
mkdir -p outer
printf '#![allow(unused_variables)]\nmod outer;\nfn used_below() {}\nfn main() {}\n' > files.rs
printf 'pub mod below;\nfn dead(a: u32) {}\n' > outer/mod.rs
printf '#!/usr/bin/env rattle\n#[warn(unused_variables)]\npub fn go(a: u32) { super::super::used_below() }\n' > outer/below.rs
finds files.rs \
    './outer/mod.rs:2:4 warning: function `dead` is never used [dead_code]' \
    './outer/below.rs:3:11 warning: unused variable: `a` [unused_variables]'

# Code that a condition leaves out is not warned about, and what it names counts as used.
printf '#[cfg(any())]\nfn gone(a: u32) { kept() }\nfn kept() {}\n' > conditions.rs
finds conditions.rs

# Each place is right in a long file, with lines that end in `\r\n` and two warnings on one line.
{
    printf 'fn main() {}\r\n\r\n'
    for index in {1..300}; do printf '// é\r\nfn f%s(a: u32, b: u32) {}\r\n' "$index"; done
} > long.rs
lint long.rs
shorten printed > found
for index in {1..300}; do
    line=$((2 * index + 2))
    printf 'long.rs:%s:%s warning: %s\n' \
        "$line" 4 "function \`f$index\` is never used [dead_code]" \
        "$line" $((5 + ${#index} + 1)) 'unused variable: `a` [unused_variables]' \
        "$line" $((5 + ${#index} + 9)) 'unused variable: `b` [unused_variables]'
done > wanted
diff wanted found

for text in 'fn main( {}' 'fn main() { let = 1; }'; do
    echo "$text" > broken.rs
    ! lint broken.rs
    grep -qF "this doesn't parse" printed
done

# Modules that import each other with `*` have more ways to look for a name than a run could try. A lookup gives up
# at some point, and the step ends at once and warns of nothing that rests on a name it could not find.
{
    for module in {0..11}; do
        printf 'mod m%s {\n' "$module"
        for other in {0..11}; do [[ $other != "$module" ]] && printf '    use super::m%s::*;\n' "$other"; done
        for name in {0..3}; do printf '    pub fn f%s() { unknown_%s(); }\n' "$name" "$name"; done
        printf '}\n'
    done
    printf 'fn main() {}\n'
} > circles.rs
timeout 60 "$rattle" lint --crate-name app --output app.lints circles.rs 2> printed || { echo "circles.rs should be done in a minute"; exit 1; }
if grep -qF "unused_must_use" printed; then echo "circles.rs: a call of a name that was not found must not warn"; exit 1; fi
