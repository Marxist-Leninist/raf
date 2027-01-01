// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// When `collect` stops at an `Err`, the items that are left drop after the ones it had collected, and not before.
struct Loud(u8);

impl Drop for Loud {
    fn drop(&mut self) {
        print!("{} ", self.0);
    }
}

fn main() {
    let items: Vec<Loud> = (0..5).map(Loud).collect();
    let all: Result<Vec<Loud>, u8> = items.into_iter().map(|item| if item.0 == 3 { Err(3) } else { Ok(item) }).collect();
    println!("{}", all.is_err());
}
