// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

//! The same where the later `Ord` is written as a path.

#[derive(PartialEq, Eq, PartialOrd)]
#[derive(std::cmp::Ord)]
struct ByPath(u8);
