// Copyright 2015-2026 Benjamin Fry <benjaminfry@me.com>
//
// Licensed under the Apache License, Version 2.0, <LICENSE-APACHE or
// https://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// https://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

//! Lock-free, zero-allocation same-thread authoritative DNS lookup table for the XDP fast path.
//!
//! Each CPU-pinned `AF_XDP` worker thread holds an immutable `Arc<FastTable>` built from
//! authoritative zone snapshots. Simple, exact-match UDP queries (`A`, `AAAA`, `NS`, `TXT`, `MX`,
//! `PTR`, `SOA`, `SRV`, `CAA`) without DNSSEC `DO=1`, wildcards, CNAME/ANAME chasing, or
//! delegations are answered directly on the worker thread into the UMEM frame buffer without
//! crossing threads, acquiring locks, or spawning Tokio tasks. Anything else falls back to the
//! standard `ServerContext::handle_request` path for full DNS semantics.

use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::proto::{
    rr::{DNSClass, LowerName, Name, RecordSet, RecordType},
    serialize::binary::{BinEncodable, BinEncoder, NameEncoding},
};

/// Maximum wire-encoded length of a DNS domain name (RFC 1035).
const MAX_WIRE_NAME_LEN: usize = 255;
/// Header size of a DNS message in bytes.
const DNS_HEADER_LEN: usize = 12;
/// Key prefix length: 2-byte qtype + 2-byte qclass.
const KEY_PREFIX_LEN: usize = 4;
/// Wire length of an empty EDNS0 OPT pseudo-record (root label + type + class + ttl + rdlen).
const EMPTY_OPT_LEN: usize = 11;
/// EDNS0 OPT record type code.
const TYPE_OPT: u16 = 41;
/// DNS IN class code.
const CLASS_IN: u16 = 1;
/// Default classic DNS UDP payload limit without EDNS0.
const CLASSIC_UDP_LIMIT: usize = 512;

/// Outcome of attempting to answer a DNS query on the same-thread fast path.
#[allow(clippy::exhaustive_enums)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastPathOutcome {
    /// Reply written into `out[..len]`.
    Replied(usize),
    /// Packet is malformed (< 12 bytes) or is a DNS response (`QR=1`): silently drop.
    Drop,
    /// Query requires the full `ServerContext::handle_request` fallback path.
    Fallback,
}

/// Pre-encoded answer section bytes for a single `(qname, qtype, IN)` authoritative entry.
#[allow(clippy::exhaustive_structs)]
#[derive(Debug, Clone)]
pub struct FastAnswer {
    /// Pre-encoded answer RRs using `0xC00C` owner pointer and uncompressed RDATA names.
    pub sections: Box<[u8]>,
    /// Number of resource records in the answer section.
    pub answer_count: u16,
    /// Optional zone identifier (for logging/metrics callbacks on fast-path hits).
    pub zone_id: u64,
}

/// Metadata emitted for a fast-path authoritative hit (pure stack copy, zero heap allocation).
#[allow(clippy::exhaustive_structs)]
#[derive(Debug, Clone, Copy)]
pub struct FastPathHit {
    /// Zone identifier associated with the matching [`FastAnswer`].
    pub zone_id: u64,
    /// Lowercased wire-format QNAME bytes (`qname_wire[..qname_len]`).
    pub qname_wire: [u8; MAX_WIRE_NAME_LEN],
    /// Length of valid bytes in `qname_wire`.
    pub qname_len: u8,
    /// Client source IP address.
    pub src_ip: std::net::IpAddr,
}

impl FastPathHit {
    /// Decodes the lowercased wire-format QNAME into a dotted FQDN string (intended to be called
    /// off the XDP hot path, e.g., on a background logging thread).
    pub fn qname_to_string(&self) -> String {
        let wire = &self.qname_wire[..usize::from(self.qname_len)];
        let mut out = String::with_capacity(wire.len().max(1));
        let mut pos = 0usize;
        while pos < wire.len() {
            let label_len = usize::from(wire[pos]);
            pos += 1;
            if label_len == 0 {
                break;
            }
            if pos + label_len > wire.len() {
                break;
            }
            for &b in &wire[pos..pos + label_len] {
                out.push(b as char);
            }
            out.push('.');
            pos += label_len;
        }
        if out.is_empty() {
            out.push('.');
        }
        out
    }
}

struct SharedFastTable {
    version: AtomicU64,
    table: RwLock<Arc<FastTable>>,
}

/// Cloneable hot-reload handle for swapping the immutable [`FastTable`] shared across CPU-pinned
/// `AF_XDP` worker threads.
///
/// Workers check only a single `AtomicU64::load(Acquire)` once per RX batch and only acquire the
/// read lock when the version number actually advances.
#[derive(Clone)]
pub struct FastTableReloader {
    shared: Arc<SharedFastTable>,
}

impl FastTableReloader {
    /// Creates a new reloader initialized with `initial`.
    pub fn new(initial: Arc<FastTable>) -> Self {
        Self {
            shared: Arc::new(SharedFastTable {
                version: AtomicU64::new(1),
                table: RwLock::new(initial),
            }),
        }
    }

    /// Publishes a new immutable [`FastTable`] snapshot for all worker threads to pick up on their
    /// next RX batch.
    pub fn update(&self, table: Arc<FastTable>) {
        let mut guard = self.shared.table.write().unwrap_or_else(|e| e.into_inner());
        *guard = table;
        drop(guard);
        self.shared.version.fetch_add(1, Ordering::Release);
    }

    /// Returns the current table version number.
    #[inline]
    pub fn version(&self) -> u64 {
        self.shared.version.load(Ordering::Acquire)
    }

    /// Returns the current table snapshot together with its version number.
    pub fn current(&self) -> (u64, Arc<FastTable>) {
        let version = self.version();
        let guard = self.shared.table.read().unwrap_or_else(|e| e.into_inner());
        (version, guard.clone())
    }
}

impl std::fmt::Debug for FastTableReloader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FastTableReloader")
            .field("version", &self.version())
            .finish()
    }
}

/// Immutable, lock-free authoritative lookup table shared across CPU-pinned XDP worker threads.
#[derive(Debug, Default)]
pub struct FastTable {
    entries: HashMap<Box<[u8]>, FastAnswer>,
}

impl FastTable {
    /// Returns the number of pre-encoded entries in the table.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the table has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up a pre-encoded entry using a raw `[qtype_be:2][qclass_be:2][lower_qname_wire]` key.
    #[inline]
    pub fn get(&self, key: &[u8]) -> Option<&FastAnswer> {
        self.entries.get(key)
    }

    /// Attempts to answer a raw DNS UDP query directly into `out`, returning the outcome.
    ///
    /// Zero heap allocations occur on hit, miss, or drop.
    pub fn try_answer(
        &self,
        query: &[u8],
        out: &mut [u8],
        server_max_payload: u16,
        has_nsid: bool,
    ) -> FastPathOutcome {
        self.try_answer_inner(query, out, server_max_payload, has_nsid)
            .0
    }

    /// Same as [`Self::try_answer`], and on [`FastPathOutcome::Replied`] populates `hit` with the
    /// matching `zone_id` and lowercased wire-format QNAME for zero-allocation hot-path logging.
    pub fn try_answer_with_hit(
        &self,
        query: &[u8],
        out: &mut [u8],
        server_max_payload: u16,
        has_nsid: bool,
        src_ip: std::net::IpAddr,
    ) -> (FastPathOutcome, Option<FastPathHit>) {
        let (outcome, hit_meta) = self.try_answer_inner(query, out, server_max_payload, has_nsid);
        let hit = hit_meta.map(|(zone_id, qname_wire, qname_len)| FastPathHit {
            zone_id,
            qname_wire,
            qname_len,
            src_ip,
        });
        (outcome, hit)
    }

    fn try_answer_inner(
        &self,
        query: &[u8],
        out: &mut [u8],
        server_max_payload: u16,
        has_nsid: bool,
    ) -> (FastPathOutcome, Option<(u64, [u8; MAX_WIRE_NAME_LEN], u8)>) {
        if query.len() < DNS_HEADER_LEN {
            return (FastPathOutcome::Drop, None);
        }

        let flags0 = query[2];
        let flags1 = query[3];
        // QR == 1 -> drop reflected responses.
        if (flags0 & 0x80) != 0 {
            return (FastPathOutcome::Drop, None);
        }
        // Only handle standard query (OPCODE == 0), TC == 0, Z == 0.
        if (flags0 & 0x78) != 0 || (flags0 & 0x02) != 0 {
            return (FastPathOutcome::Fallback, None);
        }

        let qdcount = u16::from_be_bytes([query[4], query[5]]);
        let ancount = u16::from_be_bytes([query[6], query[7]]);
        let nscount = u16::from_be_bytes([query[8], query[9]]);
        let arcount = u16::from_be_bytes([query[10], query[11]]);

        if qdcount != 1 || ancount != 0 || nscount != 0 || arcount > 1 {
            return (FastPathOutcome::Fallback, None);
        }

        // Parse and lowercase QNAME into a stack buffer with key prefix space.
        let mut key_buf = [0u8; KEY_PREFIX_LEN + MAX_WIRE_NAME_LEN];
        let Some((qname_len, question_end)) =
            parse_qname_lower(query, DNS_HEADER_LEN, &mut key_buf[KEY_PREFIX_LEN..])
        else {
            return (FastPathOutcome::Fallback, None);
        };

        if query.len() < question_end + 4 {
            return (FastPathOutcome::Fallback, None);
        }
        let qtype_bytes = [query[question_end], query[question_end + 1]];
        let qclass_bytes = [query[question_end + 2], query[question_end + 3]];
        let qclass = u16::from_be_bytes(qclass_bytes);
        if qclass != CLASS_IN {
            return (FastPathOutcome::Fallback, None);
        }
        let qend = question_end + 4;

        // Inspect optional EDNS0 OPT record (only plain version=0, DO=0, rdlen=0 allowed here).
        let (has_edns, edns_limit) = if arcount == 1 {
            if has_nsid {
                return (FastPathOutcome::Fallback, None);
            }
            let Some(client_max) = parse_plain_edns(query, qend) else {
                return (FastPathOutcome::Fallback, None);
            };
            (
                true,
                usize::from(client_max.min(server_max_payload)).max(CLASSIC_UDP_LIMIT),
            )
        } else {
            if qend != query.len() {
                return (FastPathOutcome::Fallback, None);
            }
            (false, CLASSIC_UDP_LIMIT)
        };

        key_buf[0..2].copy_from_slice(&qtype_bytes);
        key_buf[2..4].copy_from_slice(&qclass_bytes);
        let key_slice = &key_buf[..KEY_PREFIX_LEN + qname_len];

        let Some(answer) = self.get(key_slice) else {
            return (FastPathOutcome::Fallback, None);
        };

        let question_slice = &query[DNS_HEADER_LEN..qend];
        let opt_len = if has_edns { EMPTY_OPT_LEN } else { 0 };
        let Some(total_len) = DNS_HEADER_LEN
            .checked_add(question_slice.len())
            .and_then(|n| n.checked_add(answer.sections.len()))
            .and_then(|n| n.checked_add(opt_len))
        else {
            return (FastPathOutcome::Fallback, None);
        };

        if total_len > edns_limit || total_len > out.len() {
            return (FastPathOutcome::Fallback, None);
        }

        // Copy query ID and write authoritative NoError response flags.
        out[0] = query[0];
        out[1] = query[1];
        // QR = 1, OPCODE = 0, AA = 1, TC = 0, RD = copied from query.
        out[2] = 0x84 | (flags0 & 0x01);
        // RA = 0, Z = 0, AD = 0, CD = copied from query, RCODE = 0.
        out[3] = flags1 & 0x10;
        // QDCOUNT = 1.
        out[4..6].copy_from_slice(&1u16.to_be_bytes());
        // ANCOUNT.
        out[6..8].copy_from_slice(&answer.answer_count.to_be_bytes());
        // NSCOUNT = 0.
        out[8..10].copy_from_slice(&0u16.to_be_bytes());
        // ARCOUNT = 1 if plain EDNS0 echoed, else 0.
        out[10..12].copy_from_slice(&(u16::from(has_edns)).to_be_bytes());

        // Echo question verbatim (preserves 0x20 mixed-case bits).
        let mut cursor = DNS_HEADER_LEN;
        out[cursor..cursor + question_slice.len()].copy_from_slice(question_slice);
        cursor += question_slice.len();

        // Append pre-encoded answer section.
        out[cursor..cursor + answer.sections.len()].copy_from_slice(&answer.sections);
        cursor += answer.sections.len();

        // Append empty EDNS0 OPT record if requested.
        if has_edns {
            let advertised = server_max_payload.max(CLASSIC_UDP_LIMIT as u16);
            out[cursor] = 0; // root name
            out[cursor + 1..cursor + 3].copy_from_slice(&TYPE_OPT.to_be_bytes());
            out[cursor + 3..cursor + 5].copy_from_slice(&advertised.to_be_bytes());
            out[cursor + 5..cursor + 11].fill(0); // ext_rcode, version=0, flags=0, rdlen=0
            cursor += EMPTY_OPT_LEN;
        }

        let mut qname_wire = [0u8; MAX_WIRE_NAME_LEN];
        qname_wire[..qname_len].copy_from_slice(&key_buf[KEY_PREFIX_LEN..KEY_PREFIX_LEN + qname_len]);
        (
            FastPathOutcome::Replied(cursor),
            Some((answer.zone_id, qname_wire, qname_len as u8)),
        )
    }
}

/// Builder that merges snapshots from authoritative zones into a single immutable [`FastTable`].
#[derive(Default)]
pub struct FastTableBuilder {
    entries: HashMap<Box<[u8]>, FastAnswer>,
}

impl FastTableBuilder {
    /// Creates an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts eligible exact-match records from an authoritative zone snapshot.
    ///
    /// To preserve exact DNS semantics, the following are skipped and left to the fallback path:
    /// - names at or below delegation points (`NS` without `SOA` at a non-apex name);
    /// - names owning a `CNAME` or `ANAME` record;
    /// - wildcard owner names (`*.example.com.`);
    /// - record types outside `{A, AAAA, NS, TXT, MX, PTR, SOA, SRV, CAA}`.
    pub fn insert_zone(&mut self, origin: &LowerName, rrsets: &[Arc<RecordSet>]) {
        self.insert_zone_with_id(0, origin, rrsets);
    }

    /// Same as [`Self::insert_zone`], tagging each inserted entry with `zone_id` for fast-path
    /// logging callbacks.
    pub fn insert_zone_with_id(
        &mut self,
        zone_id: u64,
        origin: &LowerName,
        rrsets: &[Arc<RecordSet>],
    ) {
        let mut delegations: Vec<LowerName> = Vec::new();
        let mut soa_names: HashSet<LowerName> = HashSet::new();
        let mut alias_names: HashSet<LowerName> = HashSet::new();

        for rrset in rrsets {
            let lower = LowerName::new(rrset.name());
            match rrset.record_type() {
                RecordType::SOA => {
                    soa_names.insert(lower);
                }
                RecordType::CNAME | RecordType::ANAME => {
                    alias_names.insert(lower);
                }
                _ => {}
            }
        }

        for rrset in rrsets {
            if rrset.record_type() == RecordType::NS {
                let lower = LowerName::new(rrset.name());
                if lower != *origin && !soa_names.contains(&lower) {
                    delegations.push(lower);
                }
            }
        }

        for rrset in rrsets {
            if rrset.dns_class() != DNSClass::IN {
                continue;
            }
            // Skip line-routed or weighted RRsets so they always use the live lookup path.
            if rrset.has_line_info() || rrset.has_weight() {
                continue;
            }
            let rtype = rrset.record_type();
            if !is_fast_path_rtype(rtype) {
                continue;
            }
            let name = rrset.name();
            if name.is_wildcard() {
                continue;
            }
            let lower = LowerName::new(name);
            if alias_names.contains(&lower) {
                continue;
            }
            if delegations.iter().any(|del| del.zone_of(&lower)) {
                continue;
            }

            let Some(answer) = encode_rrset_answer(rrset, zone_id) else {
                continue;
            };
            let Some(key) = encode_key(&lower, rtype, CLASS_IN) else {
                continue;
            };
            self.entries.insert(key, answer);
        }
    }

    /// Finalizes and returns the immutable [`FastTable`].
    pub fn build(self) -> FastTable {
        FastTable {
            entries: self.entries,
        }
    }
}

fn is_fast_path_rtype(rtype: RecordType) -> bool {
    matches!(
        rtype,
        RecordType::A
            | RecordType::AAAA
            | RecordType::NS
            | RecordType::TXT
            | RecordType::MX
            | RecordType::PTR
            | RecordType::SOA
            | RecordType::SRV
            | RecordType::CAA
    )
}

fn encode_key(name: &LowerName, rtype: RecordType, class: u16) -> Option<Box<[u8]>> {
    let name_obj = Name::from(name);
    let mut name_buf = Vec::with_capacity(64);
    {
        let mut encoder = BinEncoder::new(&mut name_buf);
        encoder.name_encoding = NameEncoding::UncompressedLowercase;
        name_obj.emit(&mut encoder).ok()?;
    }
    if name_buf.len() > MAX_WIRE_NAME_LEN {
        return None;
    }
    let mut key = Vec::with_capacity(KEY_PREFIX_LEN + name_buf.len());
    key.extend_from_slice(&u16::from(rtype).to_be_bytes());
    key.extend_from_slice(&class.to_be_bytes());
    key.extend_from_slice(&name_buf);
    Some(key.into_boxed_slice())
}

fn encode_rrset_answer(rrset: &RecordSet, zone_id: u64) -> Option<FastAnswer> {
    let rtype = u16::from(rrset.record_type());
    let ttl = rrset.ttl();
    let mut sections = Vec::with_capacity(128);
    let mut rdata_buf = Vec::with_capacity(64);
    let mut count = 0u16;

    for record in rrset.records_without_rrsigs() {
        rdata_buf.clear();
        {
            let mut encoder = BinEncoder::new(&mut rdata_buf);
            encoder.name_encoding = NameEncoding::Uncompressed;
            record.data.emit(&mut encoder).ok()?;
        }
        let rdlen = u16::try_from(rdata_buf.len()).ok()?;
        // Owner name compression pointer to offset 12 (the single question QNAME).
        sections.extend_from_slice(&[0xC0, 0x0C]);
        sections.extend_from_slice(&rtype.to_be_bytes());
        sections.extend_from_slice(&CLASS_IN.to_be_bytes());
        sections.extend_from_slice(&ttl.to_be_bytes());
        sections.extend_from_slice(&rdlen.to_be_bytes());
        sections.extend_from_slice(&rdata_buf);
        count = count.checked_add(1)?;
    }

    if count == 0 {
        return None;
    }

    Some(FastAnswer {
        sections: sections.into_boxed_slice(),
        answer_count: count,
        zone_id,
    })
}

/// Parses an uncompressed DNS QNAME from `query[start..]` into `dst`, ASCII-lowercased.
/// Returns `(written_len, offset_after_root_label)`.
fn parse_qname_lower(query: &[u8], start: usize, dst: &mut [u8]) -> Option<(usize, usize)> {
    let mut pos = start;
    let mut out = 0usize;

    loop {
        let &len_byte = query.get(pos)?;
        pos += 1;
        if len_byte == 0 {
            if out >= dst.len() {
                return None;
            }
            dst[out] = 0;
            out += 1;
            return Some((out, pos));
        }
        // Reject compression pointers or extended labels in QNAME.
        if (len_byte & 0xC0) != 0 || len_byte > 63 {
            return None;
        }
        let label_len = usize::from(len_byte);
        let label = query.get(pos..pos + label_len)?;
        pos += label_len;
        if out + 1 + label_len > dst.len() {
            return None;
        }
        dst[out] = len_byte;
        out += 1;
        for &b in label {
            dst[out] = b.to_ascii_lowercase();
            out += 1;
        }
    }
}

/// Parses a plain EDNS0 OPT record with `version == 0`, `DO == 0`, and empty RDATA.
/// Returns the client's advertised UDP payload size.
fn parse_plain_edns(query: &[u8], start: usize) -> Option<u16> {
    if query.len() != start + EMPTY_OPT_LEN {
        return None;
    }
    // Root label (0), TYPE = OPT (41).
    if query[start] != 0 || u16::from_be_bytes([query[start + 1], query[start + 2]]) != TYPE_OPT {
        return None;
    }
    let udp_payload = u16::from_be_bytes([query[start + 3], query[start + 4]]);
    // ext_rcode ignored? Require 0, version == 0, flags (incl. DO) == 0, rdlen == 0.
    if query[start + 5..start + 11] != [0, 0, 0, 0, 0, 0] {
        return None;
    }
    Some(udp_payload)
}

#[cfg(test)]
mod tests {
    use std::{net::Ipv4Addr, str::FromStr};

    use crate::proto::{
        op::{Edns, Message, Query},
        rr::{
            RData,
            rdata::{A, CNAME, NS, SOA},
        },
        serialize::binary::BinDecodable,
    };

    use super::*;

    fn make_rrset(name: &str, rtype: RecordType, ttl: u32, rdata: RData) -> Arc<RecordSet> {
        let mut set = RecordSet::with_ttl(Name::from_str(name).unwrap(), rtype, ttl);
        set.add_rdata(rdata);
        Arc::new(set)
    }

    fn build_sample_table() -> FastTable {
        let origin = LowerName::from(Name::from_str("example.com.").unwrap());
        let mut rrsets = vec![
            make_rrset(
                "example.com.",
                RecordType::SOA,
                300,
                RData::SOA(SOA::new(
                    Name::from_str("ns1.example.com.").unwrap(),
                    Name::from_str("hostmaster.example.com.").unwrap(),
                    1,
                    3600,
                    600,
                    86400,
                    60,
                )),
            ),
            make_rrset(
                "www.example.com.",
                RecordType::A,
                120,
                RData::A(A(Ipv4Addr::new(192, 0, 2, 42))),
            ),
            make_rrset(
                "alias.example.com.",
                RecordType::CNAME,
                60,
                RData::CNAME(CNAME(Name::from_str("www.example.com.").unwrap())),
            ),
            make_rrset(
                "sub.example.com.",
                RecordType::NS,
                300,
                RData::NS(NS(Name::from_str("ns1.sub.example.com.").unwrap())),
            ),
            make_rrset(
                "host.sub.example.com.",
                RecordType::A,
                60,
                RData::A(A(Ipv4Addr::new(198, 51, 100, 1))),
            ),
            make_rrset(
                "*.wild.example.com.",
                RecordType::A,
                60,
                RData::A(A(Ipv4Addr::new(198, 51, 100, 2))),
            ),
        ];
        // Also verify duplicate record addition works.
        let mut multi = RecordSet::with_ttl(
            Name::from_str("multi.example.com.").unwrap(),
            RecordType::A,
            60,
        );
        multi.add_rdata(RData::A(A(Ipv4Addr::new(192, 0, 2, 1))));
        multi.add_rdata(RData::A(A(Ipv4Addr::new(192, 0, 2, 2))));
        rrsets.push(Arc::new(multi));

        let mut builder = FastTableBuilder::new();
        builder.insert_zone(&origin, &rrsets);
        builder.build()
    }

    #[test]
    fn fast_hit_preserves_mixed_case_and_edns() {
        let table = build_sample_table();
        let mut query = Message::query();
        query.metadata.id = 0x1234;
        query.metadata.recursion_desired = true;
        query.add_query(Query::new(
            Name::from_str("WwW.ExAmPlE.cOm.").unwrap(),
            RecordType::A,
        ));
        let mut edns = Edns::new();
        edns.set_max_payload(1232);
        query.edns = Some(edns);
        let mut qbytes = query.to_bytes().unwrap();
        // Force wire-level mixed case (RFC 0x20) in case `Message::to_bytes` lowercased it.
        let mixed = b"\x03WwW\x07ExAmPlE\x03cOm\x00";
        qbytes[12..12 + mixed.len()].copy_from_slice(mixed);

        let mut out = [0u8; 2048];
        let FastPathOutcome::Replied(len) = table.try_answer(&qbytes, &mut out, 1232, false) else {
            panic!("expected fast path reply");
        };

        assert_eq!(&out[12..12 + mixed.len()], mixed);
        let resp = Message::from_bytes(&out[..len]).unwrap();
        assert_eq!(resp.metadata.id, 0x1234);
        assert!(resp.metadata.authoritative);
        assert!(resp.metadata.recursion_desired);
        assert_eq!(resp.queries[0].name.to_utf8(), "WwW.ExAmPlE.cOm.");
        assert_eq!(resp.answers.len(), 1);
        assert_eq!(
            resp.answers[0].data,
            RData::A(A(Ipv4Addr::new(192, 0, 2, 42)))
        );
        assert!(resp.edns.is_some());
    }

    #[test]
    fn skips_cname_delegation_wildcard_and_do_bit() {
        let table = build_sample_table();
        let mut out = [0u8; 2048];

        for name in [
            "alias.example.com.",
            "sub.example.com.",
            "host.sub.example.com.",
            "x.wild.example.com.",
            "missing.example.com.",
        ] {
            let mut q = Message::query();
            q.add_query(Query::new(Name::from_str(name).unwrap(), RecordType::A));
            let bytes = q.to_bytes().unwrap();
            assert_eq!(
                table.try_answer(&bytes, &mut out, 1232, false),
                FastPathOutcome::Fallback,
                "expected fallback for {name}"
            );
        }

        // EDNS with DO=1 must fall back for DNSSEC.
        let mut q = Message::query();
        q.add_query(Query::new(
            Name::from_str("www.example.com.").unwrap(),
            RecordType::A,
        ));
        let mut edns = Edns::new();
        edns.flags_mut().dnssec_ok = true;
        edns.set_max_payload(1232);
        q.edns = Some(edns);
        let bytes = q.to_bytes().unwrap();
        assert_eq!(
            table.try_answer(&bytes, &mut out, 1232, false),
            FastPathOutcome::Fallback
        );
        // NSID configured also falls back when client sends EDNS.
        edns_clear_do(&mut q);
        let bytes = q.to_bytes().unwrap();
        assert_eq!(
            table.try_answer(&bytes, &mut out, 1232, true),
            FastPathOutcome::Fallback
        );
    }

    fn edns_clear_do(q: &mut Message) {
        if let Some(edns) = q.edns.as_mut() {
            edns.flags_mut().dnssec_ok = false;
        }
    }

    #[test]
    fn fast_hit_multiple_records_and_soa() {
        let table = build_sample_table();
        let mut out = [0u8; 2048];

        let mut q = Message::query();
        q.metadata.id = 0x4242;
        q.add_query(Query::new(
            Name::from_str("multi.example.com.").unwrap(),
            RecordType::A,
        ));
        let bytes = q.to_bytes().unwrap();
        let FastPathOutcome::Replied(len) = table.try_answer(&bytes, &mut out, 1232, false) else {
            panic!("expected reply");
        };
        let resp = Message::from_bytes(&out[..len]).unwrap();
        assert_eq!(resp.answers.len(), 2);

        let mut q_soa = Message::query();
        q_soa.add_query(Query::new(
            Name::from_str("example.com.").unwrap(),
            RecordType::SOA,
        ));
        let bytes = q_soa.to_bytes().unwrap();
        let FastPathOutcome::Replied(len) = table.try_answer(&bytes, &mut out, 1232, false) else {
            panic!("expected SOA reply");
        };
        let resp = Message::from_bytes(&out[..len]).unwrap();
        assert_eq!(resp.answers.len(), 1);
        assert_eq!(resp.answers[0].record_type(), RecordType::SOA);
    }

    #[test]
    fn drops_reflected_response_and_tiny_packet() {
        let table = build_sample_table();
        let mut out = [0u8; 2048];
        assert_eq!(
            table.try_answer(&[0u8; 4], &mut out, 1232, false),
            FastPathOutcome::Drop
        );
        let mut msg = Message::query();
        msg.metadata.message_type = crate::proto::op::MessageType::Response;
        let bytes = msg.to_bytes().unwrap();
        assert_eq!(
            table.try_answer(&bytes, &mut out, 1232, false),
            FastPathOutcome::Drop
        );
    }

    #[test]
    fn skips_line_routed_and_weighted_records() {
        let origin = LowerName::from(Name::from_str("example.com.").unwrap());
        let mut lined = RecordSet::with_ttl(
            Name::from_str("lined.example.com.").unwrap(),
            RecordType::A,
            60,
        );
        lined.add_rdata_line(
            RData::A(A(Ipv4Addr::new(192, 0, 2, 10))),
            Some(crate::proto::rr::LineInfo {
                country: Some("CN".to_owned()),
                ..Default::default()
            }),
        );
        let mut weighted = RecordSet::with_ttl(
            Name::from_str("weighted.example.com.").unwrap(),
            RecordType::A,
            60,
        );
        weighted.add_rdata_weight(RData::A(A(Ipv4Addr::new(192, 0, 2, 20))), 10);

        let mut builder = FastTableBuilder::new();
        builder.insert_zone(&origin, &[Arc::new(lined), Arc::new(weighted)]);
        let table = builder.build();
        assert!(table.is_empty());
    }

    #[test]
    fn reloader_and_hit_callback_metadata() {
        let origin = LowerName::from(Name::from_str("example.com.").unwrap());
        let mut b1 = FastTableBuilder::new();
        b1.insert_zone_with_id(
            42,
            &origin,
            &[make_rrset(
                "hot.example.com.",
                RecordType::A,
                60,
                RData::A(A(Ipv4Addr::new(192, 0, 2, 7))),
            )],
        );
        let reloader = FastTableReloader::new(Arc::new(b1.build()));
        let (v1, t1) = reloader.current();

        let mut q = Message::query();
        q.add_query(Query::new(
            Name::from_str("HoT.eXaMpLe.CoM.").unwrap(),
            RecordType::A,
        ));
        let qbytes = q.to_bytes().unwrap();
        let mut out = [0u8; 2048];
        let (FastPathOutcome::Replied(_), Some(hit)) = t1.try_answer_with_hit(
            &qbytes,
            &mut out,
            1232,
            false,
            std::net::IpAddr::V4(Ipv4Addr::new(198, 51, 100, 9)),
        ) else {
            panic!("expected hit");
        };
        assert_eq!(hit.zone_id, 42);
        assert_eq!(hit.qname_to_string(), "hot.example.com.");

        // Hot-reload with an empty table bumps version and updates lookup.
        reloader.update(Arc::new(FastTable::default()));
        let (v2, t2) = reloader.current();
        assert!(v2 > v1);
        assert!(t2.is_empty());
    }
}
