// Copyright 2015-2026 Benjamin Fry <benjaminfry@me.com>
//
// Licensed under the Apache License, Version 2.0, <LICENSE-APACHE or
// https://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// https://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

//! Line routing metadata attached to authoritative DNS records.

use alloc::string::String;

/// Geographic/ISP routing line info for a DNS resource record.
#[allow(clippy::exhaustive_structs)]
#[derive(Default, PartialEq, Eq, PartialOrd, Ord, Debug, Hash, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LineInfo {
    /// Country info, optional.
    pub country: Option<String>,
    /// Province info, optional.
    pub province: Option<String>,
    /// City info, optional.
    pub city: Option<String>,
    /// ISP info, optional.
    pub isp: Option<String>,
    /// Negate country match.
    #[cfg_attr(feature = "serde", serde(default))]
    pub not_country: bool,
    /// Continent info, optional.
    pub continent: Option<String>,
}
