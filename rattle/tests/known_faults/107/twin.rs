// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// Forgetting a `drain` loses the items before its range too.
fn main() {
    let mut items = vec![1, 2, 3, 4];
    std::mem::forget(items.drain(2..3));
    println!("{:?}", items);
}
