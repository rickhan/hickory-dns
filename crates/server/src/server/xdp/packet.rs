// Copyright 2015-2026 Benjamin Fry <benjaminfry@me.com>
//
// Licensed under the Apache License, Version 2.0, <LICENSE-APACHE or
// https://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// https://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

//! Zero-allocation Ethernet/VLAN/IPv4/IPv6/UDP frame parsing and in-place reply rewriting.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6};

/// Ethernet II header length in bytes.
pub const ETH_HDR_LEN: usize = 14;
/// IEEE 802.1Q / 802.1AD VLAN tag length in bytes.
pub const VLAN_HDR_LEN: usize = 4;
/// IPv4 base header length in bytes (without options).
pub const IPV4_MIN_HDR_LEN: usize = 20;
/// IPv6 base header length in bytes (without extension headers).
pub const IPV6_HDR_LEN: usize = 40;
/// UDP header length in bytes.
pub const UDP_HDR_LEN: usize = 8;

/// EtherType for IPv4.
pub const ETH_P_IP: u16 = 0x0800;
/// EtherType for IPv6.
pub const ETH_P_IPV6: u16 = 0x86DD;
/// EtherType for 802.1Q VLAN tag.
pub const ETH_P_8021Q: u16 = 0x8100;
/// EtherType for 802.1AD QinQ VLAN tag.
pub const ETH_P_8021AD: u16 = 0x88A8;

/// IP protocol number for UDP.
pub const IPPROTO_UDP: u8 = 17;

/// Maximum number of stacked VLAN tags supported.
pub const MAX_VLAN_TAGS: usize = 2;

/// IP version-specific header metadata retained for rewriting replies.
#[allow(clippy::exhaustive_enums)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpHeaderInfo {
    /// IPv4 header metadata.
    V4 {
        /// Internet Header Length in bytes (20..=60).
        ihl_bytes: usize,
        /// Source IPv4 address.
        src: Ipv4Addr,
        /// Destination IPv4 address.
        dst: Ipv4Addr,
    },
    /// IPv6 header metadata.
    V6 {
        /// Source IPv6 address.
        src: Ipv6Addr,
        /// Destination IPv6 address.
        dst: Ipv6Addr,
    },
}

/// Parsed metadata for an incoming Ethernet + optional VLAN + IPv4/IPv6 + UDP frame.
#[allow(clippy::exhaustive_structs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedUdpPacket {
    /// Source socket address.
    pub src_addr: SocketAddr,
    /// Destination socket address.
    pub dst_addr: SocketAddr,
    /// Byte offset of the IP header within the frame.
    pub l3_offset: usize,
    /// Byte offset of the UDP header within the frame.
    pub l4_offset: usize,
    /// Byte offset of the UDP payload within the frame.
    pub payload_offset: usize,
    /// Length of the UDP payload in bytes.
    pub payload_len: usize,
    /// Parsed L3 metadata.
    pub ip_info: IpHeaderInfo,
}

impl ParsedUdpPacket {
    /// Maximum UDP payload length that fits inside `frame_len` bytes when replying in-place.
    pub fn max_reply_payload_len(&self, frame_len: usize) -> usize {
        frame_len.saturating_sub(self.payload_offset)
    }
}

/// Parses an Ethernet frame containing an unfragmented IPv4 or IPv6 UDP datagram.
///
/// Supports up to two VLAN tags (802.1Q / 802.1AD). Returns `None` for non-UDP frames,
/// IPv4 fragments, IPv6 extension headers, or truncated headers/payloads.
pub fn parse_udp_packet(frame: &[u8]) -> Option<ParsedUdpPacket> {
    if frame.len() < ETH_HDR_LEN {
        return None;
    }

    let mut eth_proto = read_u16_be(frame, 12)?;
    let mut offset = ETH_HDR_LEN;
    let mut vlan_tags = 0usize;

    while eth_proto == ETH_P_8021Q || eth_proto == ETH_P_8021AD {
        if vlan_tags >= MAX_VLAN_TAGS {
            return None;
        }
        if frame.len() < offset + VLAN_HDR_LEN {
            return None;
        }
        eth_proto = read_u16_be(frame, offset + 2)?;
        offset += VLAN_HDR_LEN;
        vlan_tags += 1;
    }

    let l3_offset = offset;
    let (ip_info, l4_offset, src_ip, dst_ip) = match eth_proto {
        ETH_P_IP => {
            if frame.len() < l3_offset + IPV4_MIN_HDR_LEN {
                return None;
            }
            let ver_ihl = frame[l3_offset];
            if ver_ihl >> 4 != 4 {
                return None;
            }
            let ihl_bytes = usize::from(ver_ihl & 0x0F) * 4;
            if ihl_bytes < IPV4_MIN_HDR_LEN || frame.len() < l3_offset + ihl_bytes {
                return None;
            }
            let total_len = usize::from(read_u16_be(frame, l3_offset + 2)?);
            if total_len < ihl_bytes + UDP_HDR_LEN || frame.len() < l3_offset + total_len {
                return None;
            }
            let frag_off = read_u16_be(frame, l3_offset + 6)?;
            // Reject fragments (MF flag or non-zero fragment offset).
            if frag_off & 0x3FFF != 0 {
                return None;
            }
            if frame[l3_offset + 9] != IPPROTO_UDP {
                return None;
            }
            let src = Ipv4Addr::new(
                frame[l3_offset + 12],
                frame[l3_offset + 13],
                frame[l3_offset + 14],
                frame[l3_offset + 15],
            );
            let dst = Ipv4Addr::new(
                frame[l3_offset + 16],
                frame[l3_offset + 17],
                frame[l3_offset + 18],
                frame[l3_offset + 19],
            );
            (
                IpHeaderInfo::V4 {
                    ihl_bytes,
                    src,
                    dst,
                },
                l3_offset + ihl_bytes,
                IpAddr::V4(src),
                IpAddr::V4(dst),
            )
        }
        ETH_P_IPV6 => {
            if frame.len() < l3_offset + IPV6_HDR_LEN {
                return None;
            }
            if frame[l3_offset] >> 4 != 6 {
                return None;
            }
            // Only direct UDP next-header (extension headers fall back to kernel stack).
            if frame[l3_offset + 6] != IPPROTO_UDP {
                return None;
            }
            let payload_len = usize::from(read_u16_be(frame, l3_offset + 4)?);
            if payload_len < UDP_HDR_LEN || frame.len() < l3_offset + IPV6_HDR_LEN + payload_len {
                return None;
            }
            let src = Ipv6Addr::from(<[u8; 16]>::try_from(&frame[l3_offset + 8..l3_offset + 24]).ok()?);
            let dst =
                Ipv6Addr::from(<[u8; 16]>::try_from(&frame[l3_offset + 24..l3_offset + 40]).ok()?);
            (
                IpHeaderInfo::V6 { src, dst },
                l3_offset + IPV6_HDR_LEN,
                IpAddr::V6(src),
                IpAddr::V6(dst),
            )
        }
        _ => return None,
    };

    if frame.len() < l4_offset + UDP_HDR_LEN {
        return None;
    }

    let src_port = read_u16_be(frame, l4_offset)?;
    let dst_port = read_u16_be(frame, l4_offset + 2)?;
    let udp_len = usize::from(read_u16_be(frame, l4_offset + 4)?);
    if udp_len < UDP_HDR_LEN || frame.len() < l4_offset + udp_len {
        return None;
    }

    let payload_offset = l4_offset + UDP_HDR_LEN;
    let payload_len = udp_len - UDP_HDR_LEN;

    let src_addr = match src_ip {
        IpAddr::V4(ip) => SocketAddr::V4(SocketAddrV4::new(ip, src_port)),
        IpAddr::V6(ip) => SocketAddr::V6(SocketAddrV6::new(ip, src_port, 0, 0)),
    };
    let dst_addr = match dst_ip {
        IpAddr::V4(ip) => SocketAddr::V4(SocketAddrV4::new(ip, dst_port)),
        IpAddr::V6(ip) => SocketAddr::V6(SocketAddrV6::new(ip, dst_port, 0, 0)),
    };

    Some(ParsedUdpPacket {
        src_addr,
        dst_addr,
        l3_offset,
        l4_offset,
        payload_offset,
        payload_len,
        ip_info,
    })
}

/// Rewrites `frame` in-place to turn the parsed request frame into a UDP reply carrying `payload`.
///
/// The Ethernet and VLAN headers stay intact with source/destination MAC addresses swapped.
/// Returns the total frame length in bytes, or `None` if `payload` does not fit in `frame`.
pub fn write_udp_reply(frame: &mut [u8], req: &ParsedUdpPacket, payload: &[u8]) -> Option<usize> {
    let total_len = req.payload_offset.checked_add(payload.len())?;
    if total_len > frame.len() {
        return None;
    }
    let udp_len_usize = UDP_HDR_LEN.checked_add(payload.len())?;
    let udp_len = u16::try_from(udp_len_usize).ok()?;

    frame[req.payload_offset..total_len].copy_from_slice(payload);
    finalize_udp_reply(frame, req, payload.len(), udp_len)
}

/// Finalizes Ethernet/IP/UDP headers and checksums in-place after the reply payload has already
/// been written at `frame[req.payload_offset..req.payload_offset + payload_len]`.
///
/// Returns the total frame length in bytes, or `None` if lengths overflow or exceed `frame.len()`.
pub fn finalize_udp_reply(
    frame: &mut [u8],
    req: &ParsedUdpPacket,
    payload_len: usize,
    udp_len: u16,
) -> Option<usize> {
    let total_len = req.payload_offset.checked_add(payload_len)?;
    if total_len > frame.len() || usize::from(udp_len) != UDP_HDR_LEN + payload_len {
        return None;
    }

    // Swap Ethernet dst <-> src MAC (bytes 0..6 and 6..12).
    let (dst_mac, rest) = frame.split_at_mut(6);
    let src_mac = &mut rest[..6];
    dst_mac.swap_with_slice(src_mac);

    let l3 = req.l3_offset;
    let l4 = req.l4_offset;

    // Write swapped UDP ports and length; clear checksum before computing.
    let src_port = req.dst_addr.port();
    let dst_port = req.src_addr.port();
    write_u16_be(frame, l4, src_port);
    write_u16_be(frame, l4 + 2, dst_port);
    write_u16_be(frame, l4 + 4, udp_len);
    write_u16_be(frame, l4 + 6, 0);

    match req.ip_info {
        IpHeaderInfo::V4 {
            ihl_bytes,
            src,
            dst,
        } => {
            let ip_total_len = u16::try_from(ihl_bytes.checked_add(usize::from(udp_len))?).ok()?;
            // Swap src/dst IP addresses.
            frame[l3 + 12..l3 + 16].copy_from_slice(&dst.octets());
            frame[l3 + 16..l3 + 20].copy_from_slice(&src.octets());
            write_u16_be(frame, l3 + 2, ip_total_len);
            // Identification = 0, DF = 1.
            write_u16_be(frame, l3 + 4, 0);
            write_u16_be(frame, l3 + 6, 0x4000);
            frame[l3 + 8] = 64;
            frame[l3 + 9] = IPPROTO_UDP;
            write_u16_be(frame, l3 + 10, 0);
            let ip_csum = internet_checksum(&frame[l3..l3 + ihl_bytes]);
            write_u16_be(frame, l3 + 10, ip_csum);

            let udp_csum = ipv4_udp_checksum(dst, src, &frame[l4..total_len]);
            write_u16_be(frame, l4 + 6, udp_csum);
        }
        IpHeaderInfo::V6 { src, dst } => {
            write_u16_be(frame, l3 + 4, udp_len);
            frame[l3 + 6] = IPPROTO_UDP;
            frame[l3 + 7] = 64;
            frame[l3 + 8..l3 + 24].copy_from_slice(&dst.octets());
            frame[l3 + 24..l3 + 40].copy_from_slice(&src.octets());

            let udp_csum = ipv6_udp_checksum(dst, src, &frame[l4..total_len]);
            write_u16_be(frame, l4 + 6, udp_csum);
        }
    }

    Some(total_len)
}

/// Computes the RFC 1071 ones'-complement internet checksum over `data`.
pub fn internet_checksum(data: &[u8]) -> u16 {
    finish_checksum(checksum_partial(0, data))
}

/// Computes the IPv4 UDP checksum including pseudo-header (returns `0xFFFF` if result is `0`).
pub fn ipv4_udp_checksum(src: Ipv4Addr, dst: Ipv4Addr, udp_segment: &[u8]) -> u16 {
    let mut sum = 0u32;
    sum = checksum_partial(sum, &src.octets());
    sum = checksum_partial(sum, &dst.octets());
    sum += u32::from(IPPROTO_UDP);
    sum += udp_segment.len() as u32;
    sum = checksum_partial(sum, udp_segment);
    let csum = finish_checksum(sum);
    if csum == 0 { 0xFFFF } else { csum }
}

/// Computes the IPv6 UDP checksum including pseudo-header (returns `0xFFFF` if result is `0`).
pub fn ipv6_udp_checksum(src: Ipv6Addr, dst: Ipv6Addr, udp_segment: &[u8]) -> u16 {
    let mut sum = 0u32;
    sum = checksum_partial(sum, &src.octets());
    sum = checksum_partial(sum, &dst.octets());
    let len = (udp_segment.len() as u32).to_be_bytes();
    sum = checksum_partial(sum, &len);
    sum += u32::from(IPPROTO_UDP);
    sum = checksum_partial(sum, udp_segment);
    let csum = finish_checksum(sum);
    if csum == 0 { 0xFFFF } else { csum }
}

#[inline]
fn checksum_partial(mut sum: u32, data: &[u8]) -> u32 {
    let (chunks, remainder) = data.as_chunks::<2>();
    for chunk in chunks {
        sum += u32::from(u16::from_be_bytes(*chunk));
    }
    if let Some(&last) = remainder.first() {
        sum += u32::from(last) << 8;
    }
    sum
}

#[inline]
fn finish_checksum(mut sum: u32) -> u16 {
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    !(sum as u16)
}

#[inline]
fn read_u16_be(buf: &[u8], offset: usize) -> Option<u16> {
    let slice = buf.get(offset..offset + 2)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

#[inline]
fn write_u16_be(buf: &mut [u8], offset: usize, value: u16) {
    buf[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;

    pub(crate) fn build_ipv4_udp_frame(
        src_mac: [u8; 6],
        dst_mac: [u8; 6],
        vlan_tags: &[(u16, u16)],
        src: SocketAddrV4,
        dst: SocketAddrV4,
        payload: &[u8],
        frag_off: u16,
    ) -> Vec<u8> {
        let mut frame = Vec::new();
        frame.extend_from_slice(&dst_mac);
        frame.extend_from_slice(&src_mac);
        for &(tpid, tci) in vlan_tags {
            frame.extend_from_slice(&tpid.to_be_bytes());
            frame.extend_from_slice(&tci.to_be_bytes());
        }
        frame.extend_from_slice(&ETH_P_IP.to_be_bytes());

        let l3 = frame.len();
        let udp_len = (UDP_HDR_LEN + payload.len()) as u16;
        let ip_len = (IPV4_MIN_HDR_LEN + usize::from(udp_len)) as u16;
        frame.push(0x45);
        frame.push(0);
        frame.extend_from_slice(&ip_len.to_be_bytes());
        frame.extend_from_slice(&0u16.to_be_bytes());
        frame.extend_from_slice(&frag_off.to_be_bytes());
        frame.push(64);
        frame.push(IPPROTO_UDP);
        frame.extend_from_slice(&0u16.to_be_bytes());
        frame.extend_from_slice(&src.ip().octets());
        frame.extend_from_slice(&dst.ip().octets());

        let csum = internet_checksum(&frame[l3..l3 + IPV4_MIN_HDR_LEN]);
        write_u16_be(&mut frame, l3 + 10, csum);

        let l4 = frame.len();
        frame.extend_from_slice(&src.port().to_be_bytes());
        frame.extend_from_slice(&dst.port().to_be_bytes());
        frame.extend_from_slice(&udp_len.to_be_bytes());
        frame.extend_from_slice(&0u16.to_be_bytes());
        frame.extend_from_slice(payload);

        let ucsum = ipv4_udp_checksum(*src.ip(), *dst.ip(), &frame[l4..]);
        write_u16_be(&mut frame, l4 + 6, ucsum);
        frame
    }

    pub(crate) fn build_ipv6_udp_frame(
        src_mac: [u8; 6],
        dst_mac: [u8; 6],
        vlan_tags: &[(u16, u16)],
        src: SocketAddrV6,
        dst: SocketAddrV6,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut frame = Vec::new();
        frame.extend_from_slice(&dst_mac);
        frame.extend_from_slice(&src_mac);
        for &(tpid, tci) in vlan_tags {
            frame.extend_from_slice(&tpid.to_be_bytes());
            frame.extend_from_slice(&tci.to_be_bytes());
        }
        frame.extend_from_slice(&ETH_P_IPV6.to_be_bytes());

        let udp_len = (UDP_HDR_LEN + payload.len()) as u16;
        frame.extend_from_slice(&[0x60, 0x00, 0x00, 0x00]);
        frame.extend_from_slice(&udp_len.to_be_bytes());
        frame.push(IPPROTO_UDP);
        frame.push(64);
        frame.extend_from_slice(&src.ip().octets());
        frame.extend_from_slice(&dst.ip().octets());

        let l4 = frame.len();
        frame.extend_from_slice(&src.port().to_be_bytes());
        frame.extend_from_slice(&dst.port().to_be_bytes());
        frame.extend_from_slice(&udp_len.to_be_bytes());
        frame.extend_from_slice(&0u16.to_be_bytes());
        frame.extend_from_slice(payload);

        let ucsum = ipv6_udp_checksum(*src.ip(), *dst.ip(), &frame[l4..]);
        write_u16_be(&mut frame, l4 + 6, ucsum);
        frame
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::{build_ipv4_udp_frame, build_ipv6_udp_frame};
    use super::*;

    #[test]
    fn roundtrip_ipv4_plain_and_vlan() {
        let src_mac = [0x02, 0x00, 0x00, 0x00, 0x00, 0x01];
        let dst_mac = [0x02, 0x00, 0x00, 0x00, 0x00, 0x02];
        let src = SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 10), 53535);
        let dst = SocketAddrV4::new(Ipv4Addr::new(198, 51, 100, 53), 53);
        let query = b"hello-dns-query";
        let reply = b"hello-dns-reply-longer-payload";

        for vlans in [&[][..], &[(ETH_P_8021Q, 100)][..], &[(ETH_P_8021AD, 200), (ETH_P_8021Q, 100)][..]] {
            let mut frame = build_ipv4_udp_frame(src_mac, dst_mac, vlans, src, dst, query, 0);
            frame.resize(2048, 0);
            let parsed = parse_udp_packet(&frame).expect("should parse ipv4 udp");
            assert_eq!(parsed.src_addr, SocketAddr::V4(src));
            assert_eq!(parsed.dst_addr, SocketAddr::V4(dst));
            assert_eq!(parsed.payload_len, query.len());
            assert_eq!(
                parsed.max_reply_payload_len(frame.len()),
                frame.len() - parsed.payload_offset
            );
            assert_eq!(
                &frame[parsed.payload_offset..parsed.payload_offset + parsed.payload_len],
                query
            );

            let reply_len = write_udp_reply(&mut frame, &parsed, reply).expect("reply fits");
            assert_eq!(reply_len, parsed.payload_offset + reply.len());
            assert_eq!(&frame[0..6], &src_mac);
            assert_eq!(&frame[6..12], &dst_mac);

            let reparsed = parse_udp_packet(&frame[..reply_len]).expect("reply should parse");
            assert_eq!(reparsed.src_addr, SocketAddr::V4(dst));
            assert_eq!(reparsed.dst_addr, SocketAddr::V4(src));
            assert_eq!(
                &frame[reparsed.payload_offset..reparsed.payload_offset + reparsed.payload_len],
                reply
            );
            // Verify IPv4 header checksum == 0 over entire header.
            assert_eq!(
                internet_checksum(&frame[reparsed.l3_offset..reparsed.l3_offset + IPV4_MIN_HDR_LEN]),
                0
            );
            // Verify UDP checksum validates.
            assert_eq!(
                ipv4_udp_checksum(*dst.ip(), *src.ip(), &frame[reparsed.l4_offset..reply_len]),
                0xFFFF
            );
        }
    }

    #[test]
    fn roundtrip_ipv6_udp() {
        let src_mac = [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x01];
        let dst_mac = [0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0x02];
        let src = SocketAddrV6::new("2001:db8::1".parse().unwrap(), 40000, 0, 0);
        let dst = SocketAddrV6::new("2001:db8::53".parse().unwrap(), 53, 0, 0);
        let query = b"v6-query";
        let reply = b"v6-reply-payload!";

        let mut frame = build_ipv6_udp_frame(src_mac, dst_mac, &[(ETH_P_8021Q, 42)], src, dst, query);
        frame.resize(2048, 0);
        let parsed = parse_udp_packet(&frame).expect("should parse ipv6 udp");
        assert_eq!(parsed.src_addr, SocketAddr::V6(src));
        assert_eq!(parsed.dst_addr, SocketAddr::V6(dst));

        let reply_len = write_udp_reply(&mut frame, &parsed, reply).expect("reply fits");
        let reparsed = parse_udp_packet(&frame[..reply_len]).expect("reply parses");
        assert_eq!(reparsed.src_addr, SocketAddr::V6(dst));
        assert_eq!(reparsed.dst_addr, SocketAddr::V6(src));
        assert_eq!(
            &frame[reparsed.payload_offset..reparsed.payload_offset + reparsed.payload_len],
            reply
        );
        assert_eq!(
            ipv6_udp_checksum(*dst.ip(), *src.ip(), &frame[reparsed.l4_offset..reply_len]),
            0xFFFF
        );
    }

    #[test]
    fn rejects_fragmented_ipv4_and_triple_vlan() {
        let src_mac = [1; 6];
        let dst_mac = [2; 6];
        let src = SocketAddrV4::new(Ipv4Addr::new(10, 0, 0, 1), 1234);
        let dst = SocketAddrV4::new(Ipv4Addr::new(10, 0, 0, 2), 53);

        let frag = build_ipv4_udp_frame(src_mac, dst_mac, &[], src, dst, b"abc", 0x2000);
        assert!(parse_udp_packet(&frag).is_none());

        let triple_vlan = build_ipv4_udp_frame(
            src_mac,
            dst_mac,
            &[(ETH_P_8021Q, 1), (ETH_P_8021Q, 2), (ETH_P_8021Q, 3)],
            src,
            dst,
            b"abc",
            0,
        );
        assert!(parse_udp_packet(&triple_vlan).is_none());
    }
}
