// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// A `#[track_caller]` function that is called through a field is given the line that named it. rustc gives the line of
// the function itself.
#[track_caller]
fn line() -> u32 {
    std::panic::Location::caller().line()
}

struct Named {
    line: fn() -> u32,
}

fn main() {
    let named = Named { line };
    println!("{}", (named.line)());
}
