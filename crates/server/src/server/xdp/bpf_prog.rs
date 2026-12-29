// Copyright 2015-2026 Benjamin Fry <benjaminfry@me.com>
//
// Licensed under the Apache License, Version 2.0, <LICENSE-APACHE or
// https://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// https://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

//! Pure-Rust eBPF bytecode builder for the XDP UDP port filter program.
//!
//! No `clang`, `llvm`, or `bpfel-unknown-none` toolchain is required: the filter program is small
//! and static (Ethernet -> optional 802.1Q/802.1AD VLAN -> IPv4/IPv6 -> unfragmented UDP ->
//! optional destination IP match -> destination port match -> `bpf_redirect_map(xsks_map,
//! rx_queue_index, XDP_PASS)`). Everything else returns `XDP_PASS` to the kernel network stack.

use std::net::{Ipv4Addr, Ipv6Addr};

use super::packet::{ETH_P_8021AD, ETH_P_8021Q, ETH_P_IP, ETH_P_IPV6, IPPROTO_UDP};

/// Raw Linux `struct bpf_insn` (8 bytes).
#[repr(C)]
#[allow(clippy::exhaustive_structs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BpfInsn {
    /// BPF opcode.
    pub code: u8,
    /// Packed `dst_reg` (low nibble on LE) and `src_reg` (high nibble on LE).
    pub regs: u8,
    /// Signed jump/memory offset.
    pub off: i16,
    /// Signed 32-bit immediate constant.
    pub imm: i32,
}

impl BpfInsn {
    #[inline]
    fn new(code: u8, dst: u8, src: u8, off: i16, imm: i32) -> Self {
        #[cfg(target_endian = "little")]
        let regs = (dst & 0x0F) | ((src & 0x0F) << 4);
        #[cfg(target_endian = "big")]
        let regs = ((dst & 0x0F) << 4) | (src & 0x0F);
        Self {
            code,
            regs,
            off,
            imm,
        }
    }

    #[cfg(test)]
    #[inline]
    fn dst_reg(self) -> u8 {
        #[cfg(target_endian = "little")]
        {
            self.regs & 0x0F
        }
        #[cfg(target_endian = "big")]
        {
            self.regs >> 4
        }
    }

    #[cfg(test)]
    #[inline]
    fn src_reg(self) -> u8 {
        #[cfg(target_endian = "little")]
        {
            self.regs >> 4
        }
        #[cfg(target_endian = "big")]
        {
            self.regs & 0x0F
        }
    }
}

// Linux UAPI BPF opcode constants (from linux/bpf_common.h and linux/bpf.h).
const BPF_LD: u8 = 0x00;
const BPF_LDX: u8 = 0x01;
const BPF_ST: u8 = 0x02;
const BPF_STX: u8 = 0x03;
const BPF_ALU: u8 = 0x04;
const BPF_JMP: u8 = 0x05;
const BPF_ALU64: u8 = 0x07;

const BPF_W: u8 = 0x00;
const BPF_H: u8 = 0x08;
const BPF_B: u8 = 0x10;
const BPF_DW: u8 = 0x18;

const BPF_IMM: u8 = 0x00;
const BPF_MEM: u8 = 0x60;

const BPF_ADD: u8 = 0x00;
const BPF_AND: u8 = 0x50;
const BPF_LSH: u8 = 0x60;
const BPF_RSH: u8 = 0x70;
const BPF_MOV: u8 = 0xb0;

const BPF_JA: u8 = 0x00;
const BPF_JEQ: u8 = 0x10;
const BPF_JNE: u8 = 0x50;
const BPF_JLT: u8 = 0xa0;
const BPF_JGT: u8 = 0x20;
const BPF_CALL: u8 = 0x80;
const BPF_EXIT: u8 = 0x90;

const BPF_K: u8 = 0x00;
const BPF_X: u8 = 0x08;

const BPF_PSEUDO_MAP_FD: u8 = 1;
const BPF_FUNC_MAP_LOOKUP_ELEM: i32 = 1;
const BPF_FUNC_KTIME_GET_NS: i32 = 5;
const BPF_FUNC_REDIRECT_MAP: i32 = 51;

/// `enum xdp_action::XDP_DROP`.
pub const XDP_DROP: i32 = 1;
/// `enum xdp_action::XDP_PASS`.
pub const XDP_PASS: i32 = 2;

// Registers.
const R0: u8 = 0;
const R1: u8 = 1;
const R2: u8 = 2;
const R3: u8 = 3;
const R4: u8 = 4;
const R5: u8 = 5;
const R6: u8 = 6;
const R7: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;

// `struct xdp_md` field offsets.
const XDP_MD_DATA_OFF: i16 = 0;
const XDP_MD_DATA_END_OFF: i16 = 4;
const XDP_MD_RX_QUEUE_INDEX_OFF: i16 = 16;

/// Optional IP destination filter for the XDP program.
#[allow(clippy::exhaustive_structs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct XdpFilterSpec {
    /// Destination UDP port (host byte order, typically 53).
    pub port: u16,
    /// Optional exact IPv4 destination address to match.
    pub ipv4_dst: Option<Ipv4Addr>,
    /// Optional exact IPv6 destination address to match.
    pub ipv6_dst: Option<Ipv6Addr>,
}

/// Converts a host-order `u16` to the immediate value matching a `BPF_LDX | BPF_H` load from
/// network-byte-order packet memory.
#[inline]
fn wire_u16_imm(value: u16) -> i32 {
    i32::from(u16::from_ne_bytes(value.to_be_bytes()))
}

/// Converts 4 network-byte-order bytes into the immediate value matching a `BPF_LDX | BPF_W` load.
#[inline]
fn wire_u32_imm(bytes: [u8; 4]) -> i32 {
    u32::from_ne_bytes(bytes) as i32
}

/// File descriptors of optional IPv4 blacklist & drop-counter BPF maps.
#[allow(clippy::exhaustive_structs)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlacklistMapFds {
    /// `BPF_MAP_TYPE_HASH` (`u32` IPv4 BE -> `u64` expire `ktime_ns`, `0` = permanent).
    pub blacklist_fd: i32,
    /// `BPF_MAP_TYPE_LPM_TRIE` (`{prefixlen: u32, addr: [u8; 4]}` -> `u64` expire `ktime_ns`).
    pub blacklist_net_fd: i32,
    /// `BPF_MAP_TYPE_PERCPU_ARRAY` (`u32` key `0` -> `u64` dropped packet counter).
    pub drop_stats_fd: i32,
}

struct ProgBuilder {
    insns: Vec<BpfInsn>,
    fixups: Vec<(usize, Label)>,
    labels: [Option<usize>; 12],
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum Label {
    Vlan1 = 0,
    Vlan2 = 1,
    AfterVlan = 2,
    Ipv4 = 3,
    Ipv6 = 4,
    Redirect = 5,
    Pass = 6,
    CheckIpv4Blacklist = 7,
    CheckLpm = 8,
    Drop = 9,
    DropRet = 10,
}

impl ProgBuilder {
    fn new() -> Self {
        Self {
            insns: Vec::with_capacity(144),
            fixups: Vec::new(),
            labels: [None; 12],
        }
    }

    fn emit(&mut self, insn: BpfInsn) {
        self.insns.push(insn);
    }

    fn bind(&mut self, label: Label) {
        self.labels[label as usize] = Some(self.insns.len());
    }

    fn jmp(&mut self, code: u8, dst: u8, src: u8, imm: i32, label: Label) {
        let idx = self.insns.len();
        self.insns.push(BpfInsn::new(code, dst, src, 0, imm));
        self.fixups.push((idx, label));
    }

    fn finish(mut self) -> Vec<BpfInsn> {
        for (idx, label) in self.fixups {
            let target = self.labels[label as usize].expect("all labels must be bound");
            let off = (target as isize) - (idx as isize) - 1;
            self.insns[idx].off = i16::try_from(off).expect("BPF jump offset fits in i16");
        }
        self.insns
    }

    /// Emits `r7 = imm (zero-extended u32); if r8 != r7 goto pass` to avoid signed `i32`
    /// sign-extension hazards on older kernels when comparing IPv4/IPv6 words.
    fn jne_wire_u32(&mut self, reg: u8, bytes: [u8; 4], pass: Label) {
        let imm = wire_u32_imm(bytes);
        self.emit(BpfInsn::new(BPF_ALU | BPF_MOV | BPF_K, R7, 0, 0, imm));
        self.jmp(BPF_JMP | BPF_JNE | BPF_X, reg, R7, 0, pass);
    }
}

/// Builds the eBPF XDP bytecode referencing `xsks_map_fd`.
///
/// The emitted program passes all non-matching traffic (including fragments, IPv6 extension
/// headers, >2 VLAN tags, non-UDP, wrong port, or wrong destination IP) to the kernel via
/// `XDP_PASS`, and redirects matching frames to `xsks_map[ctx->rx_queue_index]` (falling back to
/// `XDP_PASS` if no socket is bound for that queue).
pub fn build_xdp_filter_prog(xsks_map_fd: i32, filter: XdpFilterSpec) -> Vec<BpfInsn> {
    build_xdp_filter_prog_with_blacklist(xsks_map_fd, filter, None)
}

/// Same as [`build_xdp_filter_prog`], optionally checking IPv4 `blacklist` (`HASH`) and
/// `blacklist_net` (`LPM_TRIE`) maps (with `ktime_ns` TTL expiry and per-CPU drop counter) before
/// redirecting matching UDP traffic to `AF_XDP`.
pub fn build_xdp_filter_prog_with_blacklist(
    xsks_map_fd: i32,
    filter: XdpFilterSpec,
    blacklist: Option<BlacklistMapFds>,
) -> Vec<BpfInsn> {
    let mut b = ProgBuilder::new();
    let v4_match_label = if blacklist.is_some() {
        Label::CheckIpv4Blacklist
    } else {
        Label::Redirect
    };

    // r6 = ctx; r2 = data; r3 = data_end.
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R6, R1, 0, 0));
    b.emit(BpfInsn::new(
        BPF_LDX | BPF_W | BPF_MEM,
        R2,
        R6,
        XDP_MD_DATA_OFF,
        0,
    ));
    b.emit(BpfInsn::new(
        BPF_LDX | BPF_W | BPF_MEM,
        R3,
        R6,
        XDP_MD_DATA_END_OFF,
        0,
    ));

    // Ethernet II header check (14 bytes).
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R4, R2, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R4, 0, 0, 14));
    b.jmp(BPF_JMP | BPF_JGT | BPF_X, R4, R3, 0, Label::Pass);

    // r5 = ethertype (offset 12).
    b.emit(BpfInsn::new(BPF_LDX | BPF_H | BPF_MEM, R5, R2, 12, 0));

    // Up to 2 stacked VLAN tags (802.1Q / 802.1AD).
    b.jmp(
        BPF_JMP | BPF_JEQ | BPF_K,
        R5,
        0,
        wire_u16_imm(ETH_P_8021Q),
        Label::Vlan1,
    );
    b.jmp(
        BPF_JMP | BPF_JEQ | BPF_K,
        R5,
        0,
        wire_u16_imm(ETH_P_8021AD),
        Label::Vlan1,
    );
    b.jmp(BPF_JMP | BPF_JA, 0, 0, 0, Label::AfterVlan);

    b.bind(Label::Vlan1);
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R7, R4, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R4, 0, 0, 4));
    b.jmp(BPF_JMP | BPF_JGT | BPF_X, R4, R3, 0, Label::Pass);
    b.emit(BpfInsn::new(BPF_LDX | BPF_H | BPF_MEM, R5, R7, 2, 0));

    b.jmp(
        BPF_JMP | BPF_JEQ | BPF_K,
        R5,
        0,
        wire_u16_imm(ETH_P_8021Q),
        Label::Vlan2,
    );
    b.jmp(
        BPF_JMP | BPF_JEQ | BPF_K,
        R5,
        0,
        wire_u16_imm(ETH_P_8021AD),
        Label::Vlan2,
    );
    b.jmp(BPF_JMP | BPF_JA, 0, 0, 0, Label::AfterVlan);

    b.bind(Label::Vlan2);
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R7, R4, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R4, 0, 0, 4));
    b.jmp(BPF_JMP | BPF_JGT | BPF_X, R4, R3, 0, Label::Pass);
    b.emit(BpfInsn::new(BPF_LDX | BPF_H | BPF_MEM, R5, R7, 2, 0));

    b.bind(Label::AfterVlan);
    b.jmp(
        BPF_JMP | BPF_JEQ | BPF_K,
        R5,
        0,
        wire_u16_imm(ETH_P_IP),
        Label::Ipv4,
    );
    b.jmp(
        BPF_JMP | BPF_JEQ | BPF_K,
        R5,
        0,
        wire_u16_imm(ETH_P_IPV6),
        Label::Ipv6,
    );
    b.jmp(BPF_JMP | BPF_JA, 0, 0, 0, Label::Pass);

    // IPv4 path.
    b.bind(Label::Ipv4);
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R8, R4, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R8, 0, 0, 20));
    b.jmp(BPF_JMP | BPF_JGT | BPF_X, R8, R3, 0, Label::Pass);

    b.emit(BpfInsn::new(BPF_LDX | BPF_B | BPF_MEM, R7, R4, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R8, R7, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_RSH | BPF_K, R8, 0, 0, 4));
    b.jmp(BPF_JMP | BPF_JNE | BPF_K, R8, 0, 4, Label::Pass);

    b.emit(BpfInsn::new(BPF_ALU64 | BPF_AND | BPF_K, R7, 0, 0, 0x0F));
    b.jmp(BPF_JMP | BPF_JLT | BPF_K, R7, 0, 5, Label::Pass);

    // Must be UDP.
    b.emit(BpfInsn::new(BPF_LDX | BPF_B | BPF_MEM, R8, R4, 9, 0));
    b.jmp(
        BPF_JMP | BPF_JNE | BPF_K,
        R8,
        0,
        i32::from(IPPROTO_UDP),
        Label::Pass,
    );

    // Reject IPv4 fragments (MF or offset != 0).
    b.emit(BpfInsn::new(BPF_LDX | BPF_H | BPF_MEM, R8, R4, 6, 0));
    b.emit(BpfInsn::new(
        BPF_ALU64 | BPF_AND | BPF_K,
        R8,
        0,
        0,
        wire_u16_imm(0x3FFF),
    ));
    b.jmp(BPF_JMP | BPF_JNE | BPF_K, R8, 0, 0, Label::Pass);

    // Advance R9 = L4 header (r4 + ihl * 4).
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_LSH | BPF_K, R7, 0, 0, 2));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R9, R4, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_X, R9, R7, 0, 0));

    // Optional destination IPv4 filter (must run after R7 is no longer needed).
    if let Some(ip) = filter.ipv4_dst {
        b.emit(BpfInsn::new(BPF_LDX | BPF_W | BPF_MEM, R8, R4, 16, 0));
        b.jne_wire_u32(R8, ip.octets(), Label::Pass);
    }

    // UDP header check (8 bytes).
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R8, R9, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R8, 0, 0, 8));
    b.jmp(BPF_JMP | BPF_JGT | BPF_X, R8, R3, 0, Label::Pass);

    b.emit(BpfInsn::new(BPF_LDX | BPF_H | BPF_MEM, R8, R9, 2, 0));
    if blacklist.is_some() {
        // Save IPv4 source address on stack before calling blacklist helpers.
        b.jmp(
            BPF_JMP | BPF_JNE | BPF_K,
            R8,
            0,
            wire_u16_imm(filter.port),
            Label::Pass,
        );
        b.emit(BpfInsn::new(BPF_LDX | BPF_W | BPF_MEM, R8, R4, 12, 0));
        b.emit(BpfInsn::new(BPF_STX | BPF_W | BPF_MEM, R10, R8, -8, 0));
        b.emit(BpfInsn::new(BPF_ST | BPF_W | BPF_MEM, R10, 0, -16, 32));
        b.emit(BpfInsn::new(BPF_STX | BPF_W | BPF_MEM, R10, R8, -12, 0));
        b.jmp(BPF_JMP | BPF_JA, 0, 0, 0, v4_match_label);
    } else {
        b.jmp(
            BPF_JMP | BPF_JEQ | BPF_K,
            R8,
            0,
            wire_u16_imm(filter.port),
            v4_match_label,
        );
        b.jmp(BPF_JMP | BPF_JA, 0, 0, 0, Label::Pass);
    }

    // IPv6 path (40-byte base header + 8-byte UDP header in one bounds check).
    b.bind(Label::Ipv6);
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R8, R4, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R8, 0, 0, 48));
    b.jmp(BPF_JMP | BPF_JGT | BPF_X, R8, R3, 0, Label::Pass);

    b.emit(BpfInsn::new(BPF_LDX | BPF_B | BPF_MEM, R7, R4, 0, 0));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_RSH | BPF_K, R7, 0, 0, 4));
    b.jmp(BPF_JMP | BPF_JNE | BPF_K, R7, 0, 6, Label::Pass);

    b.emit(BpfInsn::new(BPF_LDX | BPF_B | BPF_MEM, R7, R4, 6, 0));
    b.jmp(
        BPF_JMP | BPF_JNE | BPF_K,
        R7,
        0,
        i32::from(IPPROTO_UDP),
        Label::Pass,
    );

    if let Some(ip) = filter.ipv6_dst {
        let octets = ip.octets();
        for word_idx in 0..4usize {
            let off = (24 + word_idx * 4) as i16;
            let bytes = [
                octets[word_idx * 4],
                octets[word_idx * 4 + 1],
                octets[word_idx * 4 + 2],
                octets[word_idx * 4 + 3],
            ];
            b.emit(BpfInsn::new(BPF_LDX | BPF_W | BPF_MEM, R8, R4, off, 0));
            b.jne_wire_u32(R8, bytes, Label::Pass);
        }
    }

    b.emit(BpfInsn::new(BPF_LDX | BPF_H | BPF_MEM, R8, R4, 42, 0));
    b.jmp(
        BPF_JMP | BPF_JEQ | BPF_K,
        R8,
        0,
        wire_u16_imm(filter.port),
        Label::Redirect,
    );
    b.jmp(BPF_JMP | BPF_JA, 0, 0, 0, Label::Pass);

    if let Some(bl) = blacklist {
        // Check exact IPv4 blacklist HASH map (`fp - 8`).
        b.bind(Label::CheckIpv4Blacklist);
        b.emit(BpfInsn::new(
            BPF_LD | BPF_DW | BPF_IMM,
            R1,
            BPF_PSEUDO_MAP_FD,
            0,
            bl.blacklist_fd,
        ));
        b.emit(BpfInsn::new(0, 0, 0, 0, 0));
        b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R2, R10, 0, 0));
        b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R2, 0, 0, -8));
        b.emit(BpfInsn::new(
            BPF_JMP | BPF_CALL,
            0,
            0,
            0,
            BPF_FUNC_MAP_LOOKUP_ELEM,
        ));
        b.jmp(BPF_JMP | BPF_JEQ | BPF_K, R0, 0, 0, Label::CheckLpm);
        b.emit(BpfInsn::new(BPF_LDX | BPF_DW | BPF_MEM, R7, R0, 0, 0));
        b.jmp(BPF_JMP | BPF_JEQ | BPF_K, R7, 0, 0, Label::Drop);
        b.emit(BpfInsn::new(
            BPF_JMP | BPF_CALL,
            0,
            0,
            0,
            BPF_FUNC_KTIME_GET_NS,
        ));
        b.jmp(BPF_JMP | BPF_JLT | BPF_X, R0, R7, 0, Label::Drop);

        // Check CIDR IPv4 blacklist_net LPM_TRIE map (`fp - 16..fp - 8`).
        b.bind(Label::CheckLpm);
        b.emit(BpfInsn::new(
            BPF_LD | BPF_DW | BPF_IMM,
            R1,
            BPF_PSEUDO_MAP_FD,
            0,
            bl.blacklist_net_fd,
        ));
        b.emit(BpfInsn::new(0, 0, 0, 0, 0));
        b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R2, R10, 0, 0));
        b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R2, 0, 0, -16));
        b.emit(BpfInsn::new(
            BPF_JMP | BPF_CALL,
            0,
            0,
            0,
            BPF_FUNC_MAP_LOOKUP_ELEM,
        ));
        b.jmp(BPF_JMP | BPF_JEQ | BPF_K, R0, 0, 0, Label::Redirect);
        b.emit(BpfInsn::new(BPF_LDX | BPF_DW | BPF_MEM, R7, R0, 0, 0));
        b.jmp(BPF_JMP | BPF_JEQ | BPF_K, R7, 0, 0, Label::Drop);
        b.emit(BpfInsn::new(
            BPF_JMP | BPF_CALL,
            0,
            0,
            0,
            BPF_FUNC_KTIME_GET_NS,
        ));
        b.jmp(BPF_JMP | BPF_JLT | BPF_X, R0, R7, 0, Label::Drop);
        b.jmp(BPF_JMP | BPF_JA, 0, 0, 0, Label::Redirect);

        // Increment per-CPU drop counter and return XDP_DROP.
        b.bind(Label::Drop);
        b.emit(BpfInsn::new(
            BPF_LD | BPF_DW | BPF_IMM,
            R1,
            BPF_PSEUDO_MAP_FD,
            0,
            bl.drop_stats_fd,
        ));
        b.emit(BpfInsn::new(0, 0, 0, 0, 0));
        b.emit(BpfInsn::new(BPF_ST | BPF_W | BPF_MEM, R10, 0, -4, 0));
        b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_X, R2, R10, 0, 0));
        b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R2, 0, 0, -4));
        b.emit(BpfInsn::new(
            BPF_JMP | BPF_CALL,
            0,
            0,
            0,
            BPF_FUNC_MAP_LOOKUP_ELEM,
        ));
        b.jmp(BPF_JMP | BPF_JEQ | BPF_K, R0, 0, 0, Label::DropRet);
        b.emit(BpfInsn::new(BPF_LDX | BPF_DW | BPF_MEM, R1, R0, 0, 0));
        b.emit(BpfInsn::new(BPF_ALU64 | BPF_ADD | BPF_K, R1, 0, 0, 1));
        b.emit(BpfInsn::new(BPF_STX | BPF_DW | BPF_MEM, R0, R1, 0, 0));
        b.bind(Label::DropRet);
        b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_K, R0, 0, 0, XDP_DROP));
        b.emit(BpfInsn::new(BPF_JMP | BPF_EXIT, 0, 0, 0, 0));
    }

    // Redirect matching packet to XSKMAP[ctx->rx_queue_index], falling back to XDP_PASS.
    b.bind(Label::Redirect);
    b.emit(BpfInsn::new(
        BPF_LD | BPF_DW | BPF_IMM,
        R1,
        BPF_PSEUDO_MAP_FD,
        0,
        xsks_map_fd,
    ));
    b.emit(BpfInsn::new(0, 0, 0, 0, 0));
    b.emit(BpfInsn::new(
        BPF_LDX | BPF_W | BPF_MEM,
        R2,
        R6,
        XDP_MD_RX_QUEUE_INDEX_OFF,
        0,
    ));
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_K, R3, 0, 0, XDP_PASS));
    b.emit(BpfInsn::new(BPF_JMP | BPF_CALL, 0, 0, 0, BPF_FUNC_REDIRECT_MAP));
    b.emit(BpfInsn::new(BPF_JMP | BPF_EXIT, 0, 0, 0, 0));

    b.bind(Label::Pass);
    b.emit(BpfInsn::new(BPF_ALU64 | BPF_MOV | BPF_K, R0, 0, 0, XDP_PASS));
    b.emit(BpfInsn::new(BPF_JMP | BPF_EXIT, 0, 0, 0, 0));

    b.finish()
}

#[cfg(test)]
mod tests {
    use std::net::{SocketAddrV4, SocketAddrV6};

    use super::super::packet::test_helpers::{build_ipv4_udp_frame, build_ipv6_udp_frame};
    use super::*;

    const XDP_REDIRECT: u64 = 4;

    /// Minimal eBPF interpreter verifying every emitted instruction, bounds check, and branch.
    fn eval_prog(insns: &[BpfInsn], packet: &[u8], rx_queue: u32, bound_queue: Option<u32>) -> u64 {
        eval_prog_with_maps(insns, packet, rx_queue, bound_queue, None, 0)
    }

    struct MockBlacklist {
        exact: std::collections::HashMap<[u8; 4], u64>,
        cidrs: Vec<(u32, [u8; 4], u64)>,
        drops: u64,
    }

    fn eval_prog_with_maps(
        insns: &[BpfInsn],
        packet: &[u8],
        rx_queue: u32,
        bound_queue: Option<u32>,
        mut blacklist: Option<&mut MockBlacklist>,
        now_ns: u64,
    ) -> u64 {
        let mut regs = [0u64; 11];
        const CTX_BASE: u64 = 0x1000_0000;
        const PKT_BASE: u64 = 0x2000_0000;
        const STACK_BASE: u64 = 0x3000_0000;
        const STACK_SIZE: usize = 512;
        const VAL_BASE: u64 = 0x4000_0000;
        const DROP_BASE: u64 = 0x5000_0000;
        let mut stack = [0u8; STACK_SIZE];
        let mut val_slot = 0u64;
        regs[1] = CTX_BASE;
        regs[10] = STACK_BASE + STACK_SIZE as u64;

        let read_mem = |addr: u64, size: usize, stack: &[u8], val_slot: u64, drops: u64| -> u64 {
            if (CTX_BASE..CTX_BASE + 24).contains(&addr) {
                let off = (addr - CTX_BASE) as usize;
                assert_eq!(size, 4);
                return match off {
                    0 => PKT_BASE,
                    4 => PKT_BASE + packet.len() as u64,
                    16 => u64::from(rx_queue),
                    _ => panic!("unexpected ctx offset {off}"),
                };
            }
            if addr >= PKT_BASE && addr + size as u64 <= PKT_BASE + packet.len() as u64 {
                let off = (addr - PKT_BASE) as usize;
                return match size {
                    1 => u64::from(packet[off]),
                    2 => u64::from(u16::from_ne_bytes([packet[off], packet[off + 1]])),
                    4 => u64::from(u32::from_ne_bytes([
                        packet[off],
                        packet[off + 1],
                        packet[off + 2],
                        packet[off + 3],
                    ])),
                    _ => panic!("unexpected load size {size}"),
                };
            }
            if addr == VAL_BASE && size == 8 {
                return val_slot;
            }
            if addr == DROP_BASE && size == 8 {
                return drops;
            }
            if addr >= STACK_BASE && addr + size as u64 <= STACK_BASE + STACK_SIZE as u64 {
                let off = (addr - STACK_BASE) as usize;
                return match size {
                    4 => u64::from(u32::from_ne_bytes(stack[off..off + 4].try_into().unwrap())),
                    8 => u64::from_ne_bytes(stack[off..off + 8].try_into().unwrap()),
                    _ => panic!("unexpected stack load size {size}"),
                };
            }
            panic!(
                "out-of-bounds read at {addr:#x} size {size} (pkt len {})",
                packet.len()
            );
        };

        let mut pc = 0usize;
        let mut steps = 0usize;
        loop {
            steps += 1;
            assert!(steps < 500, "infinite loop detected");
            let insn = insns[pc];
            let dst = insn.dst_reg() as usize;
            let src = insn.src_reg() as usize;
            let class = insn.code & 0x07;
            let op = insn.code & 0xF0;
            let src_kind = insn.code & 0x08;
            let size = insn.code & 0x18;

            match class {
                BPF_LD => {
                    assert_eq!(insn.code, BPF_LD | BPF_DW | BPF_IMM);
                    assert_eq!(insn.src_reg(), BPF_PSEUDO_MAP_FD);
                    regs[dst] = insn.imm as u32 as u64;
                    pc += 2;
                }
                BPF_LDX => {
                    let bytes = match size {
                        BPF_B => 1,
                        BPF_H => 2,
                        BPF_W => 4,
                        BPF_DW => 8,
                        _ => panic!("unsupported ldx size {size:#x}"),
                    };
                    let addr = (regs[src] as i64 + i64::from(insn.off)) as u64;
                    let drops = blacklist.as_ref().map_or(0, |b| b.drops);
                    regs[dst] = read_mem(addr, bytes, &stack, val_slot, drops);
                    pc += 1;
                }
                BPF_ST => {
                    let addr = (regs[dst] as i64 + i64::from(insn.off)) as u64;
                    let off = (addr - STACK_BASE) as usize;
                    assert_eq!(size, BPF_W);
                    stack[off..off + 4].copy_from_slice(&(insn.imm as u32).to_ne_bytes());
                    pc += 1;
                }
                BPF_STX => {
                    let addr = (regs[dst] as i64 + i64::from(insn.off)) as u64;
                    if addr == DROP_BASE && size == BPF_DW {
                        if let Some(bl) = blacklist.as_deref_mut() {
                            bl.drops = regs[src];
                        }
                    } else {
                        let off = (addr - STACK_BASE) as usize;
                        match size {
                            BPF_W => {
                                stack[off..off + 4]
                                    .copy_from_slice(&(regs[src] as u32).to_ne_bytes());
                            }
                            BPF_DW => {
                                stack[off..off + 8].copy_from_slice(&regs[src].to_ne_bytes());
                            }
                            _ => panic!("unsupported stx size {size:#x}"),
                        }
                    }
                    pc += 1;
                }
                BPF_ALU => {
                    let rhs = if src_kind == BPF_X {
                        regs[src] as u32
                    } else {
                        insn.imm as u32
                    };
                    regs[dst] = match op {
                        BPF_MOV => u64::from(rhs),
                        _ => panic!("unsupported alu32 op {op:#x}"),
                    };
                    pc += 1;
                }
                BPF_ALU64 => {
                    let rhs = if src_kind == BPF_X {
                        regs[src]
                    } else {
                        insn.imm as i64 as u64
                    };
                    regs[dst] = match op {
                        BPF_MOV => rhs,
                        BPF_ADD => regs[dst].wrapping_add(rhs),
                        BPF_AND => regs[dst] & rhs,
                        BPF_LSH => regs[dst] << (rhs & 63),
                        BPF_RSH => regs[dst] >> (rhs & 63),
                        _ => panic!("unsupported alu64 op {op:#x}"),
                    };
                    pc += 1;
                }
                BPF_JMP => {
                    if op == BPF_CALL {
                        match insn.imm {
                            BPF_FUNC_REDIRECT_MAP => {
                                regs[0] = if bound_queue == Some(regs[2] as u32) {
                                    XDP_REDIRECT
                                } else {
                                    regs[3]
                                };
                            }
                            BPF_FUNC_KTIME_GET_NS => {
                                regs[0] = now_ns;
                            }
                            BPF_FUNC_MAP_LOOKUP_ELEM => {
                                let map_fd = regs[1] as u32;
                                let key_off = (regs[2] - STACK_BASE) as usize;
                                regs[0] = match (map_fd, blacklist.as_deref()) {
                                    (10, Some(bl)) => {
                                        let key: [u8; 4] =
                                            stack[key_off..key_off + 4].try_into().unwrap();
                                        if let Some(&exp) = bl.exact.get(&key) {
                                            val_slot = exp;
                                            VAL_BASE
                                        } else {
                                            0
                                        }
                                    }
                                    (11, Some(bl)) => {
                                        let ip = u32::from_be_bytes(
                                            stack[key_off + 4..key_off + 8].try_into().unwrap(),
                                        );
                                        if let Some(&(_, _, exp)) = bl.cidrs.iter().find(
                                            |&&(prefix, net, _)| {
                                                let mask = if prefix == 0 {
                                                    0
                                                } else {
                                                    !0u32 << (32 - prefix)
                                                };
                                                (ip & mask) == (u32::from_be_bytes(net) & mask)
                                            },
                                        ) {
                                            val_slot = exp;
                                            VAL_BASE
                                        } else {
                                            0
                                        }
                                    }
                                    (12, Some(_)) => DROP_BASE,
                                    _ => 0,
                                };
                            }
                            other => panic!("unexpected bpf helper {other}"),
                        }
                        pc += 1;
                        continue;
                    }
                    if op == BPF_EXIT {
                        return regs[0];
                    }
                    let rhs = if src_kind == BPF_X {
                        regs[src]
                    } else {
                        insn.imm as i64 as u64
                    };
                    let take = match op {
                        BPF_JA => true,
                        BPF_JEQ => regs[dst] == rhs,
                        BPF_JNE => regs[dst] != rhs,
                        BPF_JGT => regs[dst] > rhs,
                        BPF_JLT => regs[dst] < rhs,
                        _ => panic!("unsupported jmp op {op:#x}"),
                    };
                    pc = if take {
                        (pc as isize + 1 + isize::from(insn.off)) as usize
                    } else {
                        pc + 1
                    };
                }
                _ => panic!("unsupported insn class {class:#x}"),
            }
        }
    }

    #[test]
    fn redirects_matching_ipv4_and_vlan_and_passes_others() {
        let prog = build_xdp_filter_prog(
            7,
            XdpFilterSpec {
                port: 53,
                ipv4_dst: Some(Ipv4Addr::new(192, 168, 1, 53)),
                ipv6_dst: None,
            },
        );
        let mac1 = [1; 6];
        let mac2 = [2; 6];
        let src = SocketAddrV4::new(Ipv4Addr::new(10, 0, 0, 1), 12345);
        let dst = SocketAddrV4::new(Ipv4Addr::new(192, 168, 1, 53), 53);
        let wrong_ip = SocketAddrV4::new(Ipv4Addr::new(192, 168, 1, 54), 53);
        let wrong_port = SocketAddrV4::new(Ipv4Addr::new(192, 168, 1, 53), 5353);

        let pkt_match = build_ipv4_udp_frame(mac1, mac2, &[], src, dst, b"q", 0);
        assert_eq!(eval_prog(&prog, &pkt_match, 0, Some(0)), XDP_REDIRECT);
        // Unbound queue falls back to XDP_PASS.
        assert_eq!(eval_prog(&prog, &pkt_match, 1, Some(0)), XDP_PASS as u64);

        let pkt_qinq = build_ipv4_udp_frame(
            mac1,
            mac2,
            &[(ETH_P_8021AD, 10), (ETH_P_8021Q, 20)],
            src,
            dst,
            b"q",
            0,
        );
        assert_eq!(eval_prog(&prog, &pkt_qinq, 0, Some(0)), XDP_REDIRECT);

        let pkt_wrong_ip = build_ipv4_udp_frame(mac1, mac2, &[], src, wrong_ip, b"q", 0);
        assert_eq!(eval_prog(&prog, &pkt_wrong_ip, 0, Some(0)), XDP_PASS as u64);

        let pkt_wrong_port = build_ipv4_udp_frame(mac1, mac2, &[], src, wrong_port, b"q", 0);
        assert_eq!(
            eval_prog(&prog, &pkt_wrong_port, 0, Some(0)),
            XDP_PASS as u64
        );

        let pkt_frag = build_ipv4_udp_frame(mac1, mac2, &[], src, dst, b"q", 0x2000);
        assert_eq!(eval_prog(&prog, &pkt_frag, 0, Some(0)), XDP_PASS as u64);
    }

    #[test]
    fn redirects_matching_ipv6() {
        let target: Ipv6Addr = "2001:db8::53".parse().unwrap();
        let prog = build_xdp_filter_prog(
            3,
            XdpFilterSpec {
                port: 53,
                ipv4_dst: None,
                ipv6_dst: Some(target),
            },
        );
        let src = SocketAddrV6::new("2001:db8::1".parse().unwrap(), 44444, 0, 0);
        let dst = SocketAddrV6::new(target, 53, 0, 0);
        let other = SocketAddrV6::new("2001:db8::54".parse().unwrap(), 53, 0, 0);

        let pkt_ok = build_ipv6_udp_frame([1; 6], [2; 6], &[(ETH_P_8021Q, 7)], src, dst, b"q");
        assert_eq!(eval_prog(&prog, &pkt_ok, 2, Some(2)), XDP_REDIRECT);

        let pkt_other = build_ipv6_udp_frame([1; 6], [2; 6], &[], src, other, b"q");
        assert_eq!(eval_prog(&prog, &pkt_other, 2, Some(2)), XDP_PASS as u64);
    }

    #[test]
    fn drops_blacklisted_exact_and_cidr_and_allows_expired_or_clean() {
        let prog = build_xdp_filter_prog_with_blacklist(
            7,
            XdpFilterSpec {
                port: 53,
                ipv4_dst: None,
                ipv6_dst: None,
            },
            Some(BlacklistMapFds {
                blacklist_fd: 10,
                blacklist_net_fd: 11,
                drop_stats_fd: 12,
            }),
        );
        let dst = SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 53), 53);
        let perm_ip = Ipv4Addr::new(10, 1, 2, 3);
        let ttl_ip = Ipv4Addr::new(10, 1, 2, 4);
        let cidr_ip = Ipv4Addr::new(10, 99, 5, 7);
        let clean_ip = Ipv4Addr::new(10, 2, 2, 2);

        let mut bl = MockBlacklist {
            exact: [
                (perm_ip.octets(), 0),
                (ttl_ip.octets(), 1000),
            ]
            .into_iter()
            .collect(),
            cidrs: vec![(16, [10, 99, 0, 0], 2000)],
            drops: 0,
        };

        let p_perm = build_ipv4_udp_frame([1; 6], [2; 6], &[], SocketAddrV4::new(perm_ip, 1234), dst, b"q", 0);
        assert_eq!(eval_prog_with_maps(&prog, &p_perm, 0, Some(0), Some(&mut bl), 5000), XDP_DROP as u64);

        let p_ttl = build_ipv4_udp_frame([1; 6], [2; 6], &[], SocketAddrV4::new(ttl_ip, 1234), dst, b"q", 0);
        assert_eq!(eval_prog_with_maps(&prog, &p_ttl, 0, Some(0), Some(&mut bl), 500), XDP_DROP as u64);
        // Expired TTL passes through to XDP_REDIRECT.
        assert_eq!(eval_prog_with_maps(&prog, &p_ttl, 0, Some(0), Some(&mut bl), 1500), XDP_REDIRECT);

        let p_cidr = build_ipv4_udp_frame([1; 6], [2; 6], &[], SocketAddrV4::new(cidr_ip, 1234), dst, b"q", 0);
        assert_eq!(eval_prog_with_maps(&prog, &p_cidr, 0, Some(0), Some(&mut bl), 1500), XDP_DROP as u64);

        let p_clean = build_ipv4_udp_frame([1; 6], [2; 6], &[], SocketAddrV4::new(clean_ip, 1234), dst, b"q", 0);
        assert_eq!(eval_prog_with_maps(&prog, &p_clean, 0, Some(0), Some(&mut bl), 1500), XDP_REDIRECT);

        assert_eq!(bl.drops, 3);
    }
}
