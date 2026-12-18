//! Thin objc `id` alias shared by the macOS and iOS surface code.

#![allow(non_camel_case_types)]
#![allow(non_upper_case_globals)]

use objc2::runtime::{AnyObject, Bool};

pub type id = *mut AnyObject;

pub const nil: id = std::ptr::null_mut();

pub const YES: Bool = Bool::YES;

pub const NO: Bool = Bool::NO;
