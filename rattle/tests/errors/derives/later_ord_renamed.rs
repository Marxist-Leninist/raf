// Copyright 2026 Rattle Foundation contributors
// SPDX-License-Identifier: Apache-2.0

//! The same where the later `Ord` has another name here.

use std::cmp::Ord as Total;

#[derive(PartialEq, Eq, PartialOrd)]
#[derive(Total)]
struct Renamed(u8);
