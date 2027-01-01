// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

// Two writes of one `Display` impl reach the writer as one, so a writer that fails on the second is not reached by it.
use std::fmt::{self, Display, Formatter, Write};

struct Two;

impl Display for Two {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str("a")?;
        f.write_str("b")
    }
}

struct Once(u8);

impl Write for Once {
    fn write_str(&mut self, _: &str) -> fmt::Result {
        self.0 += 1;
        if self.0 == 2 { Err(fmt::Error) } else { Ok(()) }
    }
}

fn main() {
    let mut writer = Once(0);
    let written = write!(writer, "{}", Two);
    println!("{} {}", writer.0, written.is_ok());
}
