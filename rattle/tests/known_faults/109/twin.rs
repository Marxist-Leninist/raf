// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// An atomic ordering that a `load` can't have panics in Rust. From a variable it doesn't here.
use std::sync::atomic::{AtomicU8, Ordering};

fn main() {
    let order = std::hint::black_box(Ordering::Release);
    println!("{}", AtomicU8::new(1).load(order));
}
