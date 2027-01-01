// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// A `where` clause about a type with no parameter is taken as a hint, so it decides a number. rustc asks for its type.
struct Small(u8);

impl From<Small> for u32 {
    fn from(small: Small) -> u32 {
        small.0.into()
    }
}

impl From<Small> for u64 {
    fn from(small: Small) -> u64 {
        small.0.into()
    }
}

fn size(small: Small) -> usize
where
    Small: Into<u64>,
{
    let wide = small.into();
    std::mem::size_of_val(&wide)
}

fn main() {
    println!("{}", size(Small(1)));
}
