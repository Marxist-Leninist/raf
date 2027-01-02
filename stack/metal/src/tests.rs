// SPDX-License-Identifier: Apache-2.0

use super::{Error, checked_add, groups, vector_add};

#[test]
fn lengths_are_checked_before_a_device_is_needed() {
    assert_eq!(vector_add(&[], &[]), Ok(Vec::new()));
    assert_eq!(vector_add(&[], &[1]), Err(Error::LengthMismatch));
    assert_eq!(vector_add(&[1, 2], &[1]), Err(Error::LengthMismatch));
}

#[test]
fn a_partial_group_is_dispatched() {
    for (len, count) in [(0, 0), (1, 1), (63, 1), (64, 1), (65, 2), (128, 2), (129, 3)] {
        assert_eq!(groups(len), Ok(count));
    }
    assert_eq!(groups(u32::MAX as usize), Ok(1 << 26));
    if let Some(too_long) = (u32::MAX as usize).checked_add(1) {
        assert_eq!(groups(too_long), Err(Error::TooLong));
    }
}

#[test]
fn the_cpu_checks_every_sum_including_wraparound() {
    let a = [0, u32::MAX, 15, 20, 1];
    let b = [3, 1, 24, 0, u32::MAX];
    let sums = [3, 0, 39, 20, 0];
    let run = |values: &[u32]| checked_add(&a, &b, |_| Ok(values.to_vec()));
    assert_eq!(run(&sums), Ok(sums.to_vec()));
    assert_eq!(run(&sums[..4]), Err(Error::LengthMismatch));
    assert_eq!(run(&[3, 0, 39, 20, 0, 5]), Err(Error::LengthMismatch));
    for index in 0..sums.len() {
        let mut wrong = sums;
        wrong[index] ^= 1;
        assert_eq!(run(&wrong), Err(Error::Mismatch { index, expected: sums[index], got: wrong[index] }));
    }
}

#[test]
fn build_and_runtime_errors_reach_the_caller() {
    let build = checked_add(&[1], &[2], |_| Err(Error::Build("bad kernel".into())));
    assert_eq!(build, Err(Error::Build("bad kernel".into())));
    let runtime = checked_add(&[1], &[2], |_| Err(Error::Runtime("dispatch failed".into())));
    assert_eq!(runtime, Err(Error::Runtime("dispatch failed".into())));
}

#[test]
fn metal_adds_across_a_threadgroup_boundary_when_available() {
    for n in [1, 63, 64, 65, 1025] {
        let a: Vec<u32> = (0..n).map(|i| u32::MAX - i).collect();
        let b: Vec<u32> = (0..n).map(|i| 3 * i + 2).collect();
        match vector_add(&a, &b) {
            Err(Error::Unavailable) if n == 1 => return,
            Ok(out) => assert_eq!(out, (0..n).map(|i| 2 * i + 1).collect::<Vec<u32>>()),
            other => panic!("length {n}: {other:?}"),
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn a_kernel_that_does_not_compile_is_a_build_error() {
    match super::macos::invalid_source() {
        Err(Error::Unavailable) => {}
        Err(Error::Build(why)) => assert!(why.starts_with("compile: "), "{why}"),
        other => panic!("invalid Metal source: {other:?}"),
    }
}
