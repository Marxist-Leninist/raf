// SPDX-License-Identifier: Apache-2.0

use metal::{Error, vector_add};

fn main() {
    // One thread in the last group has work to do.
    let a: Vec<u32> = (0..1025).map(|i| u32::MAX - i).collect();
    let b: Vec<u32> = (0..1025).map(|i| 3 * i + 2).collect();
    match vector_add(&a, &b) {
        Ok(out) => println!("Metal and CPU agree on all {} sums", out.len()),
        Err(Error::Unavailable) => {
            eprintln!("Unavailable: no Metal device");
            std::process::exit(2);
        }
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    }
}
