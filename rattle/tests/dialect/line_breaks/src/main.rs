// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

//! This file ends its lines with CR LF, and `unix.rs` with LF alone. As in Rust, a break inside a
//! literal is one character to `stringify!`, and a rule here matches the same literal from there.

macro_rules! broken {
    ("c
d") => {
        1
    };
    ($($other:tt)*) => {
        2
    };
}

#[macro_use]
mod unix;

fn main() {
    let text = stringify!(
        "a
b"
    );
    println!("{} {}", text.len(), text);
    println!("{}", unix::call());
    println!(
        "{}",
        from_unix!(
            "e
f"
        )
    );
}
