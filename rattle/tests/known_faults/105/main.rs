// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// `nth` on a `dyn` skips the hidden type's own, where the compiler can't see that type: behind a bound.
struct Count;

impl Iterator for Count {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        Some(1)
    }

    fn nth(&mut self, _: usize) -> Option<u32> {
        Some(99)
    }
}

fn boxed<I: Iterator<Item = u32> + 'static>(items: I) -> Box<dyn Iterator<Item = u32>> {
    Box::new(items)
}

fn main() {
    println!("{:?}", boxed(Count).nth(3));
}
