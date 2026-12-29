// Copyright 2015-2026 Benjamin Fry <benjaminfry@me.com>
//
// Licensed under the Apache License, Version 2.0, <LICENSE-APACHE or
// https://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// https://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

//! Minimal Linux syscall layer for `bpf(2)`, Netlink `IFLA_XDP` attach/detach, `AF_XDP`
//! sockets/UMEM/rings, and CPU thread pinning.

use std::{
    ffi::CString,
    io,
    path::Path,
    ptr,
    sync::atomic::{AtomicU32, Ordering},
};

use tracing::warn;

use super::bpf_prog::BpfInsn;

// BPF syscall constants (from linux/bpf.h).
const BPF_MAP_CREATE: libc::c_long = 0;
const BPF_MAP_LOOKUP_ELEM: libc::c_long = 1;
const BPF_MAP_UPDATE_ELEM: libc::c_long = 2;
const BPF_MAP_DELETE_ELEM: libc::c_long = 3;
const BPF_MAP_GET_NEXT_KEY: libc::c_long = 4;
const BPF_PROG_LOAD: libc::c_long = 5;
const BPF_OBJ_PIN: libc::c_long = 6;
const BPF_OBJ_GET: libc::c_long = 7;
const BPF_LINK_CREATE: libc::c_long = 28;
const BPF_MAP_TYPE_HASH: u32 = 1;
const BPF_MAP_TYPE_PERCPU_ARRAY: u32 = 6;
const BPF_MAP_TYPE_LPM_TRIE: u32 = 11;
const BPF_MAP_TYPE_XSKMAP: u32 = 17;
const BPF_F_NO_PREALLOC: u32 = 1 << 0;
const BPF_PROG_TYPE_XDP: u32 = 6;
const BPF_XDP: u32 = 37;

// Netlink XDP constants (from linux/if_link.h).
const IFLA_XDP: u16 = 43;
const IFLA_XDP_FD: u16 = 1;
const IFLA_XDP_FLAGS: u16 = 3;
const NLA_F_NESTED: u16 = 1 << 15;

pub(crate) const XDP_FLAGS_UPDATE_IF_NOEXIST: u32 = 1 << 0;
pub(crate) const XDP_FLAGS_SKB_MODE: u32 = 1 << 1;
pub(crate) const XDP_FLAGS_DRV_MODE: u32 = 1 << 2;
pub(crate) const XDP_FLAGS_HW_MODE: u32 = 1 << 3;
const XDP_FLAGS_MODES: u32 = XDP_FLAGS_SKB_MODE | XDP_FLAGS_DRV_MODE | XDP_FLAGS_HW_MODE;

/// Returns `true` when attaching failed because another XDP program is already attached.
pub(crate) fn is_already_attached_error(err: &io::Error) -> bool {
    err.raw_os_error() == Some(libc::EBUSY) || err.kind() == io::ErrorKind::AlreadyExists
}

// AF_XDP socket constants (from linux/if_xdp.h).
const AF_XDP: libc::c_int = libc::AF_XDP;
const SOL_XDP: libc::c_int = 283;
const XDP_MMAP_OFFSETS: libc::c_int = 1;
const XDP_RX_RING: libc::c_int = 2;
const XDP_TX_RING: libc::c_int = 3;
const XDP_UMEM_REG: libc::c_int = 4;
const XDP_UMEM_FILL_RING: libc::c_int = 5;
const XDP_UMEM_COMPLETION_RING: libc::c_int = 6;
const XDP_OPTIONS: libc::c_int = 8;

const XDP_PGOFF_RX_RING: libc::off_t = 0;
const XDP_PGOFF_TX_RING: libc::off_t = 0x8000_0000;
const XDP_UMEM_PGOFF_FILL_RING: libc::off_t = 0x1_0000_0000;
const XDP_UMEM_PGOFF_COMPLETION_RING: libc::off_t = 0x1_8000_0000;

pub(crate) const XDP_COPY: u16 = 1 << 1;
pub(crate) const XDP_ZEROCOPY: u16 = 1 << 2;
pub(crate) const XDP_USE_NEED_WAKEUP: u16 = 1 << 3;
const XDP_RING_NEED_WAKEUP: u32 = 1 << 0;
const XDP_OPTIONS_ZEROCOPY: u32 = 1 << 0;

/// Owned Linux file descriptor closed on drop.
pub(crate) struct OwnedFd(libc::c_int);

impl OwnedFd {
    pub(crate) fn as_raw(&self) -> libc::c_int {
        self.0
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            // SAFETY: `self.0` is an exclusively owned valid fd.
            unsafe {
                libc::close(self.0);
            }
        }
    }
}

/// Zero-initialized `union bpf_attr` backing buffer matching Linux 5.x/6.x ABI.
#[repr(C, align(8))]
struct BpfAttr([u8; 128]);

impl BpfAttr {
    fn zeroed() -> Self {
        Self([0u8; 128])
    }

    fn put_u32(&mut self, offset: usize, val: u32) {
        self.0[offset..offset + 4].copy_from_slice(&val.to_ne_bytes());
    }

    fn put_u64(&mut self, offset: usize, val: u64) {
        self.0[offset..offset + 8].copy_from_slice(&val.to_ne_bytes());
    }

    fn put_name(&mut self, offset: usize, name: &str) {
        let bytes = name.as_bytes();
        let len = bytes.len().min(15);
        self.0[offset..offset + len].copy_from_slice(&bytes[..len]);
    }
}

fn sys_bpf(cmd: libc::c_long, attr: &BpfAttr) -> io::Result<libc::c_int> {
    // SAFETY: `attr` is properly aligned and initialized for the requested `bpf(2)` command.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_bpf,
            cmd,
            attr as *const BpfAttr,
            size_of::<BpfAttr>(),
        )
    };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc as libc::c_int)
    }
}

/// Creates a `BPF_MAP_TYPE_XSKMAP` with `max_entries` slots (`u32 -> xsk_fd`).
pub(crate) fn create_xsk_map(max_entries: u32, name: &str) -> io::Result<OwnedFd> {
    create_bpf_map(BPF_MAP_TYPE_XSKMAP, 4, 4, max_entries, 0, name)
}

pub(crate) fn create_bpf_map(
    map_type: u32,
    key_size: u32,
    value_size: u32,
    max_entries: u32,
    map_flags: u32,
    name: &str,
) -> io::Result<OwnedFd> {
    let mut attr = BpfAttr::zeroed();
    attr.put_u32(0, map_type);
    attr.put_u32(4, key_size);
    attr.put_u32(8, value_size);
    attr.put_u32(12, max_entries);
    attr.put_u32(16, map_flags);
    attr.put_name(28, name);

    let fd = sys_bpf(BPF_MAP_CREATE, &attr).map_err(|err| {
        io::Error::new(
            err.kind(),
            format!(
                "BPF_MAP_CREATE (type={map_type}, name={name}, max_entries={max_entries}) failed: {err} \
                 (requires CAP_BPF/CAP_SYS_ADMIN)"
            ),
        )
    })?;
    Ok(OwnedFd(fd))
}

/// Pins a BPF object fd to `path` on `bpffs`.
pub(crate) fn bpf_obj_pin(fd: libc::c_int, path: &Path) -> io::Result<()> {
    let c_path = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid bpffs path"))?;
    let mut attr = BpfAttr::zeroed();
    attr.put_u64(0, c_path.as_ptr() as u64);
    attr.put_u32(8, fd as u32);
    sys_bpf(BPF_OBJ_PIN, &attr).map(|_| ())
}

/// Opens an existing pinned BPF object from `bpffs`.
pub(crate) fn bpf_obj_get(path: &Path) -> io::Result<OwnedFd> {
    let c_path = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid bpffs path"))?;
    let mut attr = BpfAttr::zeroed();
    attr.put_u64(0, c_path.as_ptr() as u64);
    sys_bpf(BPF_OBJ_GET, &attr).map(OwnedFd)
}

/// Result of opening or creating the three IPv4 blacklist maps.
/// Freshly-created maps are only pinned after `set_xdp_fd` succeeds, so an `EBUSY` fallback to
/// pure UDP never leaves stale pinned maps behind on `bpffs`.
pub(crate) struct PreparedBlacklistMaps {
    pub(crate) blacklist: OwnedFd,
    pub(crate) blacklist_net: OwnedFd,
    pub(crate) drop_stats: OwnedFd,
    pub(crate) pin_if_needed: Vec<(libc::c_int, std::path::PathBuf)>,
}

impl PreparedBlacklistMaps {
    /// Pins any freshly created maps once XDP attachment has succeeded.
    pub(crate) fn commit_pins(&self) -> io::Result<()> {
        for (fd, path) in &self.pin_if_needed {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            if let Err(err) = bpf_obj_pin(*fd, path) {
                if err.kind() != io::ErrorKind::AlreadyExists {
                    return Err(err);
                }
            }
        }
        Ok(())
    }
}

/// Opens existing pinned blacklist maps from `pin_dir`, or creates fresh anonymous maps queued
/// to be pinned via [`PreparedBlacklistMaps::commit_pins`] once XDP attach succeeds.
pub(crate) fn prepare_blacklist_maps(
    pin_dir: Option<&Path>,
    max_ips: u32,
    max_cidrs: u32,
) -> io::Result<PreparedBlacklistMaps> {
    let mut pin_if_needed = Vec::new();
    let mut open_one = |name: &str,
                        map_type: u32,
                        key_size: u32,
                        value_size: u32,
                        max_entries: u32,
                        map_flags: u32,
                        bpf_name: &str|
     -> io::Result<OwnedFd> {
        if let Some(dir) = pin_dir {
            let path = dir.join(name);
            if path.exists() {
                if let Ok(fd) = bpf_obj_get(&path) {
                    return Ok(fd);
                }
            }
            let fd = create_bpf_map(map_type, key_size, value_size, max_entries, map_flags, bpf_name)?;
            pin_if_needed.push((fd.as_raw(), path));
            return Ok(fd);
        }
        create_bpf_map(map_type, key_size, value_size, max_entries, map_flags, bpf_name)
    };

    let blacklist = open_one(
        "blacklist",
        BPF_MAP_TYPE_HASH,
        4,
        8,
        max_ips,
        0,
        "hickory_bl",
    )?;
    let blacklist_net = open_one(
        "blacklist_net",
        BPF_MAP_TYPE_LPM_TRIE,
        8,
        8,
        max_cidrs,
        BPF_F_NO_PREALLOC,
        "hickory_bl_net",
    )?;
    let drop_stats = open_one(
        "drop_stats",
        BPF_MAP_TYPE_PERCPU_ARRAY,
        4,
        8,
        1,
        0,
        "hickory_drops",
    )?;

    Ok(PreparedBlacklistMaps {
        blacklist,
        blacklist_net,
        drop_stats,
        pin_if_needed,
    })
}

pub(crate) fn bpf_map_update_bytes(map_fd: libc::c_int, key: &[u8], value: &[u8]) -> io::Result<()> {
    let mut attr = BpfAttr::zeroed();
    attr.put_u32(0, map_fd as u32);
    attr.put_u64(8, key.as_ptr() as u64);
    attr.put_u64(16, value.as_ptr() as u64);
    attr.put_u64(24, 0);
    sys_bpf(BPF_MAP_UPDATE_ELEM, &attr).map(|_| ())
}

pub(crate) fn bpf_map_delete_bytes(map_fd: libc::c_int, key: &[u8]) -> io::Result<()> {
    let mut attr = BpfAttr::zeroed();
    attr.put_u32(0, map_fd as u32);
    attr.put_u64(8, key.as_ptr() as u64);
    match sys_bpf(BPF_MAP_DELETE_ELEM, &attr) {
        Ok(_) => Ok(()),
        Err(err) if err.raw_os_error() == Some(libc::ENOENT) => Ok(()),
        Err(err) => Err(err),
    }
}

pub(crate) fn bpf_map_flush(map_fd: libc::c_int, key_len: usize) -> io::Result<()> {
    let mut cur_key: Option<Vec<u8>> = None;
    let mut next_key = vec![0u8; key_len];
    let mut to_delete = Vec::new();
    loop {
        let mut attr = BpfAttr::zeroed();
        attr.put_u32(0, map_fd as u32);
        if let Some(ref k) = cur_key {
            attr.put_u64(8, k.as_ptr() as u64);
        }
        attr.put_u64(16, next_key.as_mut_ptr() as u64);
        match sys_bpf(BPF_MAP_GET_NEXT_KEY, &attr) {
            Ok(_) => {
                to_delete.push(next_key.clone());
                cur_key = Some(next_key.clone());
            }
            Err(err) if err.raw_os_error() == Some(libc::ENOENT) => break,
            Err(err) => return Err(err),
        }
    }
    for key in to_delete {
        bpf_map_delete_bytes(map_fd, &key)?;
    }
    Ok(())
}

/// Sums a single `u64` counter stored at key `0` in a `BPF_MAP_TYPE_PERCPU_ARRAY`.
pub(crate) fn read_percpu_u64(map_fd: libc::c_int) -> io::Result<u64> {
    let num_cpus = num_possible_cpus();
    let mut values = vec![0u64; num_cpus];
    let key = 0u32;
    let mut attr = BpfAttr::zeroed();
    attr.put_u32(0, map_fd as u32);
    attr.put_u64(8, (&key as *const u32) as u64);
    attr.put_u64(16, values.as_mut_ptr() as u64);
    sys_bpf(BPF_MAP_LOOKUP_ELEM, &attr)?;
    Ok(values.into_iter().sum())
}

fn num_possible_cpus() -> usize {
    if let Ok(content) = std::fs::read_to_string("/sys/devices/system/cpu/possible") {
        let s = content.trim();
        let mut max_id = 0usize;
        let mut found = false;
        for part in s.split(',') {
            if let Some((_, end)) = part.split_once('-') {
                if let Ok(v) = end.parse::<usize>() {
                    max_id = max_id.max(v);
                    found = true;
                }
            } else if let Ok(v) = part.parse::<usize>() {
                max_id = max_id.max(v);
                found = true;
            }
        }
        if found {
            return max_id + 1;
        }
    }
    // SAFETY: standard POSIX sysconf query.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_CONF) };
    if n > 0 { n as usize } else { 1 }
}

/// Returns current monotonic clock time in nanoseconds (matching `bpf_ktime_get_ns()`).
pub(crate) fn monotonic_now_ns() -> io::Result<u64> {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid writable `timespec`.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64))
}

/// Updates an entry `(queue_id -> xsk_fd)` inside an `XSKMAP`.
pub(crate) fn update_xsk_map(map_fd: libc::c_int, queue_id: u32, xsk_fd: libc::c_int) -> io::Result<()> {
    let mut attr = BpfAttr::zeroed();
    let key = queue_id;
    let value = xsk_fd as u32;
    attr.put_u32(0, map_fd as u32);
    attr.put_u64(8, (&key as *const u32) as u64);
    attr.put_u64(16, (&value as *const u32) as u64);
    attr.put_u64(24, 0); // BPF_ANY

    sys_bpf(BPF_MAP_UPDATE_ELEM, &attr).map(|_| ()).map_err(|err| {
        io::Error::new(
            err.kind(),
            format!("BPF_MAP_UPDATE_ELEM (queue_id={queue_id}) failed: {err}"),
        )
    })
}

/// Loads an XDP eBPF program and returns its fd, capturing the verifier log on failure.
pub(crate) fn load_xdp_prog(insns: &[BpfInsn], name: &str) -> io::Result<OwnedFd> {
    let license = b"Dual MIT/GPL\0";
    let mut log_buf = vec![0u8; 64 * 1024];

    let mut attr = BpfAttr::zeroed();
    attr.put_u32(0, BPF_PROG_TYPE_XDP);
    attr.put_u32(4, u32::try_from(insns.len()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "BPF program too large"))?);
    attr.put_u64(8, insns.as_ptr() as u64);
    attr.put_u64(16, license.as_ptr() as u64);
    attr.put_u32(24, 1); // log_level
    attr.put_u32(28, log_buf.len() as u32);
    attr.put_u64(32, log_buf.as_mut_ptr() as u64);
    attr.put_name(48, name);

    match sys_bpf(BPF_PROG_LOAD, &attr) {
        Ok(fd) => Ok(OwnedFd(fd)),
        Err(err) => {
            let end = log_buf.iter().position(|&b| b == 0).unwrap_or(log_buf.len());
            let verifier_log = String::from_utf8_lossy(&log_buf[..end]);
            Err(io::Error::new(
                err.kind(),
                format!(
                    "BPF_PROG_LOAD (XDP) failed: {err} (requires CAP_BPF/CAP_NET_ADMIN)\nverifier log:\n{verifier_log}"
                ),
            ))
        }
    }
}

/// Resolves a network interface name (e.g., `eth0`) to its kernel ifindex.
pub(crate) fn if_nametoindex(name: &str) -> io::Result<u32> {
    let c_name = CString::new(name)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, format!("invalid interface name: {name}")))?;
    // SAFETY: `c_name` is a valid NUL-terminated string.
    let idx = unsafe { libc::if_nametoindex(c_name.as_ptr()) };
    if idx == 0 {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("interface `{name}` not found: {}", io::Error::last_os_error()),
        ))
    } else {
        Ok(idx)
    }
}

/// Attaches (or detaches when `prog_fd == -1`) an XDP program via Netlink `RTM_SETLINK`.
pub(crate) fn set_xdp_fd(ifindex: u32, prog_fd: libc::c_int, flags: u32) -> io::Result<()> {
    // SAFETY: standard netlink socket creation.
    let raw_fd = unsafe {
        libc::socket(
            libc::AF_NETLINK,
            libc::SOCK_RAW | libc::SOCK_CLOEXEC,
            libc::NETLINK_ROUTE,
        )
    };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let sock = OwnedFd(raw_fd);

    let mut addr: libc::sockaddr_nl = unsafe { std::mem::zeroed() };
    addr.nl_family = libc::AF_NETLINK as u16;
    // SAFETY: binding an AF_NETLINK socket to kernel PID 0.
    let bind_rc = unsafe {
        libc::bind(
            sock.as_raw(),
            (&addr as *const libc::sockaddr_nl).cast(),
            size_of::<libc::sockaddr_nl>() as libc::socklen_t,
        )
    };
    if bind_rc < 0 {
        return Err(io::Error::last_os_error());
    }

    // Message layout: nlmsghdr (16) + ifinfomsg (16) + nested IFLA_XDP (4 + 8 + 8) = 52 bytes.
    const MSG_LEN: usize = 52;
    let mut buf = [0u8; MSG_LEN];

    // nlmsghdr
    buf[0..4].copy_from_slice(&(MSG_LEN as u32).to_ne_bytes()); // nlmsg_len
    buf[4..6].copy_from_slice(&libc::RTM_SETLINK.to_ne_bytes()); // nlmsg_type
    buf[6..8].copy_from_slice(&((libc::NLM_F_REQUEST | libc::NLM_F_ACK) as u16).to_ne_bytes()); // nlmsg_flags
    buf[8..12].copy_from_slice(&1u32.to_ne_bytes()); // nlmsg_seq
    // nlmsg_pid = 0

    // ifinfomsg (offset 16..32): ifi_family = AF_UNSPEC, ifi_index at offset +4.
    buf[20..24].copy_from_slice(&(ifindex as i32).to_ne_bytes());

    // Nested nlattr IFLA_XDP (offset 32..52): length = 20.
    buf[32..34].copy_from_slice(&20u16.to_ne_bytes());
    buf[34..36].copy_from_slice(&(IFLA_XDP | NLA_F_NESTED).to_ne_bytes());

    // IFLA_XDP_FD (offset 36..44).
    buf[36..38].copy_from_slice(&8u16.to_ne_bytes());
    buf[38..40].copy_from_slice(&IFLA_XDP_FD.to_ne_bytes());
    buf[40..44].copy_from_slice(&prog_fd.to_ne_bytes());

    // IFLA_XDP_FLAGS (offset 44..52).
    buf[44..46].copy_from_slice(&8u16.to_ne_bytes());
    buf[46..48].copy_from_slice(&IFLA_XDP_FLAGS.to_ne_bytes());
    buf[48..52].copy_from_slice(&flags.to_ne_bytes());

    // SAFETY: `buf` is fully initialized and `sock.as_raw()` is a bound netlink socket.
    let sent = unsafe { libc::send(sock.as_raw(), buf.as_ptr().cast(), buf.len(), 0) };
    if sent < 0 {
        return Err(io::Error::last_os_error());
    }

    // Receive NLMSG_ERROR ACK.
    let mut ack = [0u8; 4096];
    // SAFETY: `ack` is writable and sized to receive a standard netlink ACK message.
    let recvd = unsafe { libc::recv(sock.as_raw(), ack.as_mut_ptr().cast(), ack.len(), 0) };
    if recvd < 0 {
        return Err(io::Error::last_os_error());
    }
    let recvd = recvd as usize;
    if recvd < 20 {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short netlink ACK response",
        ));
    }
    let msg_type = u16::from_ne_bytes([ack[4], ack[5]]);
    if msg_type != libc::NLMSG_ERROR as u16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected netlink message type {msg_type}"),
        ));
    }
    let err_code = i32::from_ne_bytes([ack[16], ack[17], ack[18], ack[19]]);
    if err_code != 0 {
        return Err(io::Error::from_raw_os_error(-err_code));
    }
    Ok(())
}

/// Creates an unpinned `BPF_LINK_TYPE_XDP` link so the kernel automatically detaches the XDP
/// program when the link fd is closed (including on `SIGKILL` or process crash).
fn create_xdp_link(ifindex: u32, prog_fd: libc::c_int, mode_flag: u32) -> io::Result<OwnedFd> {
    let mut attr = BpfAttr::zeroed();
    attr.put_u32(0, prog_fd as u32); // link_create.prog_fd
    attr.put_u32(4, ifindex); // link_create.target_ifindex
    attr.put_u32(8, BPF_XDP); // link_create.attach_type
    attr.put_u32(12, mode_flag & XDP_FLAGS_MODES); // link_create.flags
    sys_bpf(BPF_LINK_CREATE, &attr).map(OwnedFd)
}

/// Returns `true` when `BPF_LINK_CREATE` for `BPF_XDP` is unsupported by this kernel.
fn is_bpf_link_unsupported(err: &io::Error) -> bool {
    matches!(
        err.raw_os_error(),
        Some(libc::EINVAL | libc::ENOSYS | libc::E2BIG)
    )
}

/// Attaches `prog_fd` to `ifindex` for `mode_flag` (`DRV`/`SKB`/`HW`).
///
/// When `replace_existing` is `false`, prefers `BPF_LINK_CREATE` (`BPF_XDP`, Linux 5.9+) so the
/// kernel automatically detaches the program on any process exit (including `SIGKILL`/crash), and
/// falls back to Netlink `RTM_SETLINK` with `XDP_FLAGS_UPDATE_IF_NOEXIST` on older kernels.
/// Both paths refuse to overwrite an already-attached XDP program (`EBUSY`).
pub(crate) fn attach_xdp_mode(
    ifindex: u32,
    prog_fd: libc::c_int,
    mode_flag: u32,
    replace_existing: bool,
) -> io::Result<(u32, Option<OwnedFd>)> {
    let mode = mode_flag & XDP_FLAGS_MODES;
    if replace_existing {
        set_xdp_fd(ifindex, prog_fd, mode)?;
        return Ok((mode, None));
    }

    match create_xdp_link(ifindex, prog_fd, mode) {
        Ok(link) => Ok((mode, Some(link))),
        Err(err) if is_bpf_link_unsupported(&err) => {
            let flags = mode | XDP_FLAGS_UPDATE_IF_NOEXIST;
            set_xdp_fd(ifindex, prog_fd, flags)?;
            Ok((flags, None))
        }
        Err(err) => Err(err),
    }
}

/// RAII guard that detaches the XDP program from `ifindex` on drop.
///
/// When backed by a `bpf_link` fd (`link.is_some()`), closing the fd triggers automatic kernel
/// detachment even on abrupt termination (`SIGKILL`/OOM/crash). Otherwise falls back to Netlink
/// `RTM_SETLINK` detachment.
pub(crate) struct XdpAttachment {
    ifindex: u32,
    flags: u32,
    link: Option<OwnedFd>,
    _prog: OwnedFd,
    _xsk_map: OwnedFd,
}

impl XdpAttachment {
    pub(crate) fn new(
        ifindex: u32,
        flags: u32,
        link: Option<OwnedFd>,
        prog: OwnedFd,
        xsk_map: OwnedFd,
    ) -> Self {
        Self {
            ifindex,
            flags,
            link,
            _prog: prog,
            _xsk_map: xsk_map,
        }
    }

    pub(crate) fn map_fd(&self) -> libc::c_int {
        self._xsk_map.as_raw()
    }

    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn uses_bpf_link(&self) -> bool {
        self.link.is_some()
    }
}

impl Drop for XdpAttachment {
    fn drop(&mut self) {
        if self.link.take().is_some() {
            // Closing the bpf_link fd automatically detaches the XDP program in kernel space.
            return;
        }
        let detach_flags = self.flags & XDP_FLAGS_MODES;
        if let Err(error) = set_xdp_fd(self.ifindex, -1, detach_flags) {
            warn!(
                ifindex = self.ifindex,
                flags = detach_flags,
                %error,
                "failed to detach XDP program on shutdown"
            );
        }
    }
}

/// Pins the current OS thread to a single logical CPU core via `sched_setaffinity`.
pub(crate) fn pin_current_thread_to_cpu(cpu: usize) -> io::Result<()> {
    // SAFETY: zeroed `cpu_set_t` is valid.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `CPU_ZERO` / `CPU_SET` operate on `set`.
    unsafe {
        libc::CPU_ZERO(&mut set);
        if cpu >= libc::CPU_SETSIZE as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("cpu id {cpu} exceeds CPU_SETSIZE ({})", libc::CPU_SETSIZE),
            ));
        }
        libc::CPU_SET(cpu, &mut set);
        let rc = libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set);
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct XdpRingOffset {
    producer: u64,
    consumer: u64,
    desc: u64,
    flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct XdpMmapOffsets {
    rx: XdpRingOffset,
    tx: XdpRingOffset,
    fr: XdpRingOffset,
    cr: XdpRingOffset,
}

#[repr(C)]
struct XdpUmemReg {
    addr: u64,
    len: u64,
    chunk_size: u32,
    headroom: u32,
    flags: u32,
}

#[repr(C)]
struct SockaddrXdp {
    sxdp_family: u16,
    sxdp_flags: u16,
    sxdp_ifindex: u32,
    sxdp_queue_id: u32,
    sxdp_shared_umem_fd: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct XdpDesc {
    pub(crate) addr: u64,
    pub(crate) len: u32,
    pub(crate) options: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct XdpOptions {
    flags: u32,
}

/// Memory-mapped region released with `munmap` on drop.
struct MmapRegion {
    ptr: *mut libc::c_void,
    len: usize,
}

// SAFETY: `MmapRegion` owns an exclusive anonymous/ring mapping; access is synchronized by the
// owning `XskSocket` (which is only moved once to its dedicated queue worker thread).
unsafe impl Send for MmapRegion {}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: `ptr`/`len` came from a matching `mmap` call.
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }
}

struct RingPtrs<T> {
    _region: MmapRegion,
    producer: *mut AtomicU32,
    consumer: *mut AtomicU32,
    flags: *mut AtomicU32,
    desc: *mut T,
    mask: u32,
    cached_prod: u32,
    cached_cons: u32,
}

// SAFETY: Exclusively owned by a single queue worker thread.
unsafe impl<T> Send for RingPtrs<T> {}

impl<T: Copy> RingPtrs<T> {
    fn needs_wakeup(&self) -> bool {
        // SAFETY: `flags` points inside the live mmapped ring header.
        unsafe { (*self.flags).load(Ordering::Acquire) & XDP_RING_NEED_WAKEUP != 0 }
    }

    fn prod_free(&mut self, size: u32) -> u32 {
        let free = self.cached_cons.wrapping_sub(self.cached_prod);
        if free > 0 {
            return free;
        }
        // SAFETY: `consumer` points inside the live mmapped ring header.
        let cons = unsafe { (*self.consumer).load(Ordering::Acquire) };
        self.cached_cons = cons.wrapping_add(size);
        self.cached_cons.wrapping_sub(self.cached_prod)
    }

    fn push_one(&mut self, value: T) {
        let idx = self.cached_prod & self.mask;
        // SAFETY: caller ensured `prod_free() > 0`, so slot `idx` is owned by the producer.
        unsafe {
            ptr::write(self.desc.add(idx as usize), value);
        }
        self.cached_prod = self.cached_prod.wrapping_add(1);
    }

    fn commit_prod(&self) {
        // SAFETY: publishes all descriptor writes with Release ordering.
        unsafe {
            (*self.producer).store(self.cached_prod, Ordering::Release);
        }
    }

    fn cons_available(&mut self) -> u32 {
        let avail = self.cached_prod.wrapping_sub(self.cached_cons);
        if avail > 0 {
            return avail;
        }
        // SAFETY: `producer` points inside the live mmapped ring header.
        let prod = unsafe { (*self.producer).load(Ordering::Acquire) };
        self.cached_prod = prod;
        self.cached_prod.wrapping_sub(self.cached_cons)
    }

    fn pop_one(&mut self) -> T {
        let idx = self.cached_cons & self.mask;
        // SAFETY: caller ensured `cons_available() > 0`, so slot `idx` is published by kernel.
        let value = unsafe { ptr::read(self.desc.add(idx as usize)) };
        self.cached_cons = self.cached_cons.wrapping_add(1);
        value
    }

    fn commit_cons(&self) {
        // SAFETY: releases consumed slots to kernel with Release ordering.
        unsafe {
            (*self.consumer).store(self.cached_cons, Ordering::Release);
        }
    }
}

fn mmap_ring<T>(
    fd: libc::c_int,
    offset: XdpRingOffset,
    size: u32,
    pgoff: libc::off_t,
) -> io::Result<RingPtrs<T>> {
    let map_len = offset.desc as usize + (size as usize) * size_of::<T>();
    // SAFETY: maps kernel-owned AF_XDP ring memory at `pgoff`.
    let base = unsafe {
        libc::mmap(
            ptr::null_mut(),
            map_len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_POPULATE,
            fd,
            pgoff,
        )
    };
    if base == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    let byte_base = base.cast::<u8>();
    // SAFETY: offsets come from `getsockopt(XDP_MMAP_OFFSETS)` and stay within `map_len`.
    unsafe {
        let producer = byte_base.add(offset.producer as usize).cast::<AtomicU32>();
        let consumer = byte_base.add(offset.consumer as usize).cast::<AtomicU32>();
        let flags = byte_base.add(offset.flags as usize).cast::<AtomicU32>();
        let desc = byte_base.add(offset.desc as usize).cast::<T>();
        Ok(RingPtrs {
            _region: MmapRegion {
                ptr: base,
                len: map_len,
            },
            producer,
            consumer,
            flags,
            desc,
            mask: size - 1,
            cached_prod: (*producer).load(Ordering::Acquire),
            cached_cons: (*consumer).load(Ordering::Acquire),
        })
    }
}

fn setsockopt_val<T>(fd: libc::c_int, optname: libc::c_int, val: &T) -> io::Result<()> {
    // SAFETY: `val` is valid for `sizeof(T)` bytes.
    let rc = unsafe {
        libc::setsockopt(
            fd,
            SOL_XDP,
            optname,
            (val as *const T).cast(),
            size_of::<T>() as libc::socklen_t,
        )
    };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Complete `AF_XDP` socket with dedicated UMEM and all four ring buffers.
pub(crate) struct XskSocket {
    fd: OwnedFd,
    umem: MmapRegion,
    frame_size: usize,
    fill_size: u32,
    tx_size: u32,
    rx: RingPtrs<XdpDesc>,
    tx: RingPtrs<XdpDesc>,
    fr: RingPtrs<u64>,
    cr: RingPtrs<u64>,
    use_need_wakeup: bool,
    zerocopy: bool,
}

impl XskSocket {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        ifindex: u32,
        queue_id: u32,
        frame_count: u32,
        frame_size: u32,
        rx_size: u32,
        tx_size: u32,
        fill_size: u32,
        comp_size: u32,
        bind_mode_flags: u16,
        use_need_wakeup: bool,
    ) -> io::Result<Self> {
        let umem_len = (frame_count as usize)
            .checked_mul(frame_size as usize)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "UMEM size overflow"))?;

        // SAFETY: anonymous private mapping for UMEM packet buffers.
        let umem_ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                umem_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_POPULATE,
                -1,
                0,
            )
        };
        if umem_ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let umem = MmapRegion {
            ptr: umem_ptr,
            len: umem_len,
        };

        // SAFETY: standard AF_XDP socket creation.
        let raw_fd = unsafe { libc::socket(AF_XDP, libc::SOCK_RAW | libc::SOCK_CLOEXEC, 0) };
        if raw_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd = OwnedFd(raw_fd);

        let reg = XdpUmemReg {
            addr: umem.ptr as u64,
            len: umem.len as u64,
            chunk_size: frame_size,
            headroom: 0,
            flags: 0,
        };
        setsockopt_val(fd.as_raw(), XDP_UMEM_REG, &reg).map_err(|err| {
            io::Error::new(
                err.kind(),
                format!("XDP_UMEM_REG failed: {err} (check RLIMIT_MEMLOCK / frame_size)"),
            )
        })?;
        setsockopt_val(fd.as_raw(), XDP_UMEM_FILL_RING, &fill_size)?;
        setsockopt_val(fd.as_raw(), XDP_UMEM_COMPLETION_RING, &comp_size)?;
        setsockopt_val(fd.as_raw(), XDP_RX_RING, &rx_size)?;
        setsockopt_val(fd.as_raw(), XDP_TX_RING, &tx_size)?;

        let mut offsets = XdpMmapOffsets::default();
        let mut optlen = size_of::<XdpMmapOffsets>() as libc::socklen_t;
        // SAFETY: queries kernel ring offsets into properly sized `XdpMmapOffsets`.
        let rc = unsafe {
            libc::getsockopt(
                fd.as_raw(),
                SOL_XDP,
                XDP_MMAP_OFFSETS,
                (&mut offsets as *mut XdpMmapOffsets).cast(),
                &mut optlen,
            )
        };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }

        let fr = mmap_ring::<u64>(fd.as_raw(), offsets.fr, fill_size, XDP_UMEM_PGOFF_FILL_RING)?;
        let cr = mmap_ring::<u64>(
            fd.as_raw(),
            offsets.cr,
            comp_size,
            XDP_UMEM_PGOFF_COMPLETION_RING,
        )?;
        let rx = mmap_ring::<XdpDesc>(fd.as_raw(), offsets.rx, rx_size, XDP_PGOFF_RX_RING)?;
        let tx = mmap_ring::<XdpDesc>(fd.as_raw(), offsets.tx, tx_size, XDP_PGOFF_TX_RING)?;

        let mut sxdp_flags = bind_mode_flags;
        if use_need_wakeup {
            sxdp_flags |= XDP_USE_NEED_WAKEUP;
        }
        let sxdp = SockaddrXdp {
            sxdp_family: AF_XDP as u16,
            sxdp_flags,
            sxdp_ifindex: ifindex,
            sxdp_queue_id: queue_id,
            sxdp_shared_umem_fd: 0,
        };
        // SAFETY: binds the AF_XDP socket to `(ifindex, queue_id)`.
        let bind_rc = unsafe {
            libc::bind(
                fd.as_raw(),
                (&sxdp as *const SockaddrXdp).cast(),
                size_of::<SockaddrXdp>() as libc::socklen_t,
            )
        };
        if bind_rc < 0 {
            let err = io::Error::last_os_error();
            return Err(io::Error::new(
                err.kind(),
                format!(
                    "AF_XDP bind failed (ifindex={ifindex}, queue={queue_id}, flags={sxdp_flags:#x}): {err}"
                ),
            ));
        }

        let mut opts = XdpOptions { flags: 0 };
        let mut opts_len = size_of::<XdpOptions>() as libc::socklen_t;
        // SAFETY: reads active socket mode flags (zero-copy vs copy).
        let zerocopy = unsafe {
            libc::getsockopt(
                fd.as_raw(),
                SOL_XDP,
                XDP_OPTIONS,
                (&mut opts as *mut XdpOptions).cast(),
                &mut opts_len,
            ) == 0
                && (opts.flags & XDP_OPTIONS_ZEROCOPY) != 0
        };

        Ok(Self {
            fd,
            umem,
            frame_size: frame_size as usize,
            fill_size,
            tx_size,
            rx,
            tx,
            fr,
            cr,
            use_need_wakeup,
            zerocopy,
        })
    }

    pub(crate) fn fd(&self) -> libc::c_int {
        self.fd.as_raw()
    }

    pub(crate) fn is_zerocopy(&self) -> bool {
        self.zerocopy
    }

    pub(crate) fn umem_len(&self) -> usize {
        self.umem.len
    }

    pub(crate) fn frame_size(&self) -> usize {
        self.frame_size
    }

    /// Masks off any driver-added headroom offset to recover the aligned UMEM chunk base address
    /// expected by the Fill Ring.
    pub(crate) fn chunk_base(&self, addr: u64) -> u64 {
        addr & !(self.frame_size as u64 - 1)
    }

    /// Returns a mutable slice from `addr` through the end of its owning UMEM chunk.
    pub(crate) fn frame_mut(&mut self, addr: u64) -> Option<&mut [u8]> {
        let start = addr as usize;
        let base = self.chunk_base(addr) as usize;
        let end = base.checked_add(self.frame_size)?;
        if start < base || start >= end || end > self.umem.len {
            return None;
        }
        let len = end - start;
        // SAFETY: `start..end` is within the exclusively owned UMEM region.
        Some(unsafe { std::slice::from_raw_parts_mut(self.umem.ptr.cast::<u8>().add(start), len) })
    }

    /// Returns a mutable slice covering the received packet bytes `addr..addr+len` within UMEM.
    pub(crate) fn frame_slice_mut(&mut self, addr: u64, _len: u32) -> Option<&mut [u8]> {
        self.frame_mut(addr)
    }

    pub(crate) fn pop_rx(&mut self, batch: &mut Vec<XdpDesc>, max_batch: usize) -> usize {
        let avail = self.rx.cons_available().min(max_batch as u32);
        for _ in 0..avail {
            batch.push(self.rx.pop_one());
        }
        if avail > 0 {
            self.rx.commit_cons();
        }
        avail as usize
    }

    pub(crate) fn reap_completions(&mut self, free_pool: &mut Vec<u64>) -> usize {
        let avail = self.cr.cons_available();
        let mask = !(self.frame_size as u64 - 1);
        for _ in 0..avail {
            free_pool.push(self.cr.pop_one() & mask);
        }
        if avail > 0 {
            self.cr.commit_cons();
        }
        avail as usize
    }

    pub(crate) fn refill_fill_ring(&mut self, free_pool: &mut Vec<u64>, reserve_frames: usize) -> usize {
        let space = self.fr.prod_free(self.fill_size) as usize;
        let avail = free_pool.len().saturating_sub(reserve_frames);
        let count = space.min(avail);
        for _ in 0..count {
            if let Some(addr) = free_pool.pop() {
                self.fr.push_one(addr);
            }
        }
        if count > 0 {
            self.fr.commit_prod();
        }
        count
    }

    pub(crate) fn push_tx(&mut self, addr: u64, len: u32) -> bool {
        if self.tx.prod_free(self.tx_size) == 0 {
            return false;
        }
        self.tx.push_one(XdpDesc {
            addr,
            len,
            options: 0,
        });
        true
    }

    pub(crate) fn commit_tx(&self) {
        self.tx.commit_prod();
    }

    pub(crate) fn kick_tx(&self) -> io::Result<()> {
        if self.use_need_wakeup && !self.tx.needs_wakeup() {
            return Ok(());
        }
        // SAFETY: zero-length `sendto` wakes the kernel AF_XDP TX engine.
        let rc = unsafe {
            libc::sendto(
                self.fd.as_raw(),
                ptr::null(),
                0,
                libc::MSG_DONTWAIT,
                ptr::null(),
                0,
            )
        };
        if rc < 0 {
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::ENOBUFS | libc::EAGAIN | libc::EBUSY) => Ok(()),
                _ => Err(err),
            }
        } else {
            Ok(())
        }
    }

    pub(crate) fn poll_wait(&self, want_tx: bool, timeout_ms: i32) -> io::Result<()> {
        if self.use_need_wakeup && !want_tx && !self.fr.needs_wakeup() {
            return Ok(());
        }
        let mut pfd = libc::pollfd {
            fd: self.fd.as_raw(),
            events: libc::POLLIN | if want_tx { libc::POLLOUT } else { 0 },
            revents: 0,
        };
        // SAFETY: single stack `pollfd` passed to `poll(2)`.
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                return Ok(());
            }
            return Err(err);
        }
        Ok(())
    }
}
