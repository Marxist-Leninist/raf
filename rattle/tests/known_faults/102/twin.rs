// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// A derived `==` compares the fields in their written order, and rustc compares those of a primitive type first.
struct Loud(u8);

impl PartialEq for Loud {
    fn eq(&self, other: &Loud) -> bool {
        println!("eq {}", self.0);
        self.0 == other.0
    }
}

#[derive(PartialEq)]
struct Pair {
    loud: Loud,
    number: u8,
}

fn main() {
    println!("{}", Pair { loud: Loud(1), number: 1 } == Pair { loud: Loud(1), number: 2 });
}
