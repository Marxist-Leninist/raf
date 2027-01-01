// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// `zip(..).count()` takes an item more from the first slice than it counts. In Rust it takes as many.
fn main() {
    let mut left = [1, 2, 3, 4, 5].iter();
    let pairs = left.by_ref().zip([10, 20, 30].iter()).count();
    println!("{} {:?}", pairs, left.next());
}
