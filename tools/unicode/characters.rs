// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

//! Prints what Rust's library says of each character: its code, its properties, its lowercase and its uppercase.
//! The first line is the version of Unicode. `tables.py` runs this and says what each property is.

use std::io::{BufWriter, Write};

fn codes(characters: impl Iterator<Item = char>) -> String {
    let codes: Vec<String> = characters.map(|it| format!("{:x}", it as u32)).collect();
    codes.join(",")
}

fn main() -> std::io::Result<()> {
    let mut out = BufWriter::new(std::io::stdout());
    let (major, minor, update) = char::UNICODE_VERSION;
    writeln!(out, "{major}.{minor}.{update}")?;
    for it in '\0'..=char::MAX {
        // A sigma is written another way at the end of a word. This asks what it takes the character beside it for.
        let ends_a_word = format!("{it}\u{3a3}").to_lowercase().ends_with('\u{3c2}');
        let is_passed_over = !ends_a_word && format!("a\u{3a3}{it}b").to_lowercase().starts_with("a\u{3c3}");
        // 330 lowercase letters, such as U+02B0, are passed over too, and `is_final_sigma` does that before it asks
        // for a cased one. So the table doesn't call them cased. Their own cases go by `is_lowercase`.
        let is_cased = !is_passed_over && (ends_a_word || it.is_lowercase() || it.is_uppercase());
        let properties = [
            it.is_alphabetic(),
            it.is_numeric(),
            it.is_lowercase(),
            it.is_uppercase(),
            is_cased,
            is_passed_over,
            // The library escapes ASCII without the table, so there only the control characters count.
            if it.is_ascii() { it.is_ascii_control() } else { it.escape_debug().count() > 1 },
            it.to_uppercase().count() > 1,
        ];
        let byte = properties.iter().rev().fold(0, |byte, it| byte << 1 | u8::from(*it));
        writeln!(out, "{:x} {byte:x} {} {}", it as u32, codes(it.to_lowercase()), codes(it.to_uppercase()))?;
    }
    out.flush()
}
