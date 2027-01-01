// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// What is left of an array after a pattern drops in an order that goes by what that pattern moved. In rustc, what
// another pattern of the function moves counts too, even one that doesn't run.
struct Loud(u8);

impl Drop for Loud {
    fn drop(&mut self) {
        print!("{} ", self.0);
    }
}

fn take(items: [Loud; 5], third: bool) {
    if third {
        let [_, _, _third, ..] = items;
    } else {
        let [_, _second, ..] = items;
    }
}

fn main() {
    take([Loud(0), Loud(1), Loud(2), Loud(3), Loud(4)], false);
    println!();
}
