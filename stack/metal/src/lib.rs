// SPDX-License-Identifier: Apache-2.0

//! One Metal compute kernel. Check every sum on the CPU before returning the GPU's answer.

#[cfg(target_os = "macos")]
mod macos;

#[cfg(test)]
mod tests;

const THREADS: usize = 64;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// This system has no Metal device.
    Unavailable,
    LengthMismatch,
    TooLong,
    Build(String),
    Runtime(String),
    Mismatch {
        index: usize,
        expected: u32,
        got: u32,
    },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable => f.write_str("Metal is unavailable"),
            Self::LengthMismatch => f.write_str("the vectors have different lengths"),
            Self::TooLong => f.write_str("the vector is too long for the kernel"),
            Self::Build(why) => write!(f, "could not build the Metal kernel: {why}"),
            Self::Runtime(why) => write!(f, "could not run the Metal kernel: {why}"),
            Self::Mismatch { index, expected, got } => {
                write!(f, "element {index}: CPU gave {expected}, Metal gave {got}")
            }
        }
    }
}

impl std::error::Error for Error {}

fn groups(len: usize) -> Result<usize, Error> {
    // The kernel takes a uint count. Divide before rounding up so the addition fits.
    if len > u32::MAX as usize {
        return Err(Error::TooLong);
    }
    Ok(len.div_ceil(THREADS))
}

/// Add equal-length vectors modulo 2^32. Empty vectors need no device.
/// A nonempty answer always comes from Metal and has passed the CPU check.
pub fn vector_add(a: &[u32], b: &[u32]) -> Result<Vec<u32>, Error> {
    checked_add(a, b, |count| run(a, b, count))
}

// Tests can supply a wrong answer or a driver error even on a machine without Metal.
fn checked_add(
    a: &[u32],
    b: &[u32],
    dispatch: impl FnOnce(usize) -> Result<Vec<u32>, Error>,
) -> Result<Vec<u32>, Error> {
    if a.len() != b.len() {
        return Err(Error::LengthMismatch);
    }
    let count = groups(a.len())?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let out = dispatch(count)?;
    if out.len() != a.len() {
        return Err(Error::LengthMismatch);
    }
    for (index, &got) in out.iter().enumerate() {
        let expected = a[index].wrapping_add(b[index]);
        if got != expected {
            return Err(Error::Mismatch { index, expected, got });
        }
    }
    Ok(out)
}

#[cfg(target_os = "macos")]
use macos::run;

#[cfg(not(target_os = "macos"))]
fn run(_: &[u32], _: &[u32], _: usize) -> Result<Vec<u32>, Error> {
    Err(Error::Unavailable)
}
