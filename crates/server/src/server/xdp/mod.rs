// Copyright 2015-2026 Benjamin Fry <benjaminfry@me.com>
//
// Licensed under the Apache License, Version 2.0, <LICENSE-APACHE or
// https://apache.org/licenses/LICENSE-2.0> or the MIT license <LICENSE-MIT or
// https://opensource.org/licenses/MIT>, at your option. This file may not be
// copied, modified, or distributed except according to those terms.

//! Linux `AF_XDP` transport with CPU-pinned same-thread authoritative in-memory lookup.
//!
//! Each configured NIC queue gets a dedicated OS thread (optionally pinned to a CPU core via
//! `sched_setaffinity`) that polls its `AF_XDP` socket directly:
//! 1. Receives raw Ethernet frames from the RX ring (zero-copy when supported by the driver).
//! 2. Parses Ethernet / VLAN (up to QinQ) / IPv4 / IPv6 / UDP in-place.
//! 3. Attempts a lock-free, zero-allocation lookup against the shared immutable [`FastTable`]
//!    built from authoritative zones (`FileZoneHandler`, `InMemoryZoneHandler`, read-only
//!    `SqliteZoneHandler`).
//! 4. On a hit, writes the DNS reply and swaps L2/L3/L4 headers + checksums directly in the UMEM
//!    frame and submits it to the TX ring — **no `tokio::spawn`, no locks, no cross-thread hop**.
//! 5. On a miss or complex query (wildcards, CNAME chains, delegations, DNSSEC `DO=1`, `NSID`,
//!    `External` zones, UPDATE, AXFR, etc.), dispatches the query through the existing
//!    `ServerContext::handle_request` on the Tokio runtime and transmits the reply back over the
//!    same `AF_XDP` TX ring when ready.

pub mod bpf_prog;
pub mod fast_table;
pub mod packet;
#[cfg(target_os = "linux")]
mod sys;

use std::time::Duration;

#[cfg(target_os = "linux")]
use std::{
    collections::VecDeque,
    io,
    net::{Ipv4Addr, Ipv6Addr},
    num::NonZero,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
};

#[cfg(target_os = "linux")]
use bytes::Bytes;
#[cfg(target_os = "linux")]
use tokio::{runtime::Handle, task::JoinHandle, time::MissedTickBehavior};
#[cfg(target_os = "linux")]
use tracing::{debug, error, info, warn};

#[cfg(target_os = "linux")]
use crate::{
    net::{NetError, xfer::Protocol},
    server::{RequestHandler, SealedTransport, ServerContext, sanitize_src_address},
};

pub use fast_table::{FastAnswer, FastPathHit, FastPathOutcome, FastTable, FastTableBuilder, FastTableReloader};

/// Callback invoked directly on the `AF_XDP` worker thread after a fast-path reply is encoded.
///
/// Implementations should be fast and non-blocking (e.g., `try_send` to a bounded channel).
pub type FastPathHitCallback = Arc<dyn Fn(&FastPathHit) + Send + Sync + 'static>;

#[cfg(not(target_os = "linux"))]
use std::sync::Arc;

#[cfg(target_os = "linux")]
use self::{
    bpf_prog::{BlacklistMapFds, XdpFilterSpec, build_xdp_filter_prog_with_blacklist},
    fast_table::FastPathOutcome as Fpo,
    packet::{ParsedUdpPacket, finalize_udp_reply, parse_udp_packet, write_udp_reply},
    sys::{
        OwnedFd, XDP_COPY, XDP_FLAGS_DRV_MODE, XDP_FLAGS_HW_MODE, XDP_FLAGS_SKB_MODE,
        XDP_ZEROCOPY, XdpAttachment, XskSocket, attach_xdp_mode, bpf_map_delete_bytes,
        bpf_map_flush, bpf_map_update_bytes, create_xsk_map, if_nametoindex,
        is_already_attached_error, load_xdp_prog, monotonic_now_ns, pin_current_thread_to_cpu,
        prepare_blacklist_maps, read_percpu_u64, update_xsk_map,
    },
};

/// XDP program attachment mode.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum XdpMode {
    /// Try native driver mode (`drv`) first and fall back to generic (`skb`) mode.
    #[default]
    Auto,
    /// Generic kernel `skb` mode (works on virtually all interfaces including `veth`).
    Skb,
    /// Native driver `drv` mode (high performance, requires driver support).
    Native,
    /// Offloaded hardware `hw` mode.
    Hw,
}

/// `AF_XDP` socket data path mode.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum XdpSocketMode {
    /// Let the kernel choose zero-copy when supported, otherwise copy mode.
    #[default]
    Auto,
    /// Force copy mode (`XDP_COPY`).
    Copy,
    /// Force zero-copy mode (`XDP_ZEROCOPY`).
    ZeroCopy,
}

/// Configuration for the [`Xdp`] transport.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct XdpConfig {
    /// Network interface name to attach XDP to (e.g., `"eth0"`).
    pub interface: String,
    /// Destination UDP port to redirect (typically `53`).
    pub port: u16,
    /// Optional IPv4 destination address filter (if set, only matching IPv4 packets redirect).
    pub ipv4_dst: Option<Ipv4Addr>,
    /// Optional IPv6 destination address filter (if set, only matching IPv6 packets redirect).
    pub ipv6_dst: Option<Ipv6Addr>,
    /// NIC RX/TX queue IDs to bind `AF_XDP` sockets to.
    pub queues: Vec<u32>,
    /// Optional CPU core IDs to pin each queue worker thread to (parallel to `queues`).
    ///
    /// When empty, queue `q` is automatically pinned to `cpu_id = q % available_parallelism`.
    /// Set explicitly when dedicating isolated cores to DNS processing.
    pub cpu_cores: Option<Vec<usize>>,
    /// XDP attach mode.
    pub mode: XdpMode,
    /// `AF_XDP` socket copy/zero-copy mode.
    pub socket_mode: XdpSocketMode,
    /// Enable `XDP_USE_NEED_WAKEUP` flag for lower CPU usage when sharing cores with the driver.
    pub use_need_wakeup: bool,
    /// Number of UMEM frames per queue (must be a power of two).
    pub frame_count: u32,
    /// Size of each UMEM frame in bytes (`2048` or `4096`).
    pub frame_size: u32,
    /// Ring descriptor count for RX/TX/Fill/Completion rings (must be a power of two).
    pub ring_size: u32,
    /// Maximum packets popped from RX ring per iteration.
    pub batch_size: usize,
    /// Maximum in-flight fallback requests dispatched to the Tokio runtime per queue.
    pub max_concurrent_fallback: usize,
    /// Poll timeout in milliseconds when idle (controls shutdown responsiveness).
    pub poll_timeout_ms: i32,
    /// Whether to pin queue worker threads to CPU cores.
    pub pin_threads: bool,
    /// If `false` (the default), attach with `XDP_FLAGS_UPDATE_IF_NOEXIST` so an existing XDP
    /// program on the interface is never overwritten (`Xdp::new` returns `EBUSY` instead).
    pub replace_existing: bool,
    /// Optional `bpffs` directory (e.g., `"/sys/fs/bpf/sudns"`) where IPv4 `blacklist`,
    /// `blacklist_net`, and `drop_stats` maps are pinned for cross-process updates.
    ///
    /// When `enable_blacklist` is `true` and `blacklist_pin_dir` is `None`, anonymous maps are
    /// created and managed via [`Xdp::blacklist`].
    pub blacklist_pin_dir: Option<PathBuf>,
    /// Enable kernel-space IPv4 blacklist (`HASH` + `LPM_TRIE`) and per-CPU drop counter inside
    /// the XDP program before redirecting UDP packets to `AF_XDP`.
    pub enable_blacklist: bool,
    /// Maximum entries in the exact IPv4 `blacklist` hash map.
    pub blacklist_max_ips: u32,
    /// Maximum entries in the CIDR IPv4 `blacklist_net` LPM trie map.
    pub blacklist_max_cidrs: u32,
    /// Interval for periodic aggregated `info!` statistics logging (`fast_hits`, `fallbacks`,
    /// `drops`, and optional `blacklist_drops`). Set to `None` to disable periodic logging.
    pub stats_log_interval: Option<Duration>,
}

impl XdpConfig {
    /// Creates a new [`XdpConfig`] with sensible defaults for the given interface and port.
    pub fn new(interface: impl Into<String>, port: u16) -> Self {
        Self {
            interface: interface.into(),
            port,
            ipv4_dst: None,
            ipv6_dst: None,
            queues: vec![0],
            cpu_cores: None,
            mode: XdpMode::Auto,
            socket_mode: XdpSocketMode::Auto,
            use_need_wakeup: true,
            frame_count: 4096,
            frame_size: 2048,
            ring_size: 2048,
            batch_size: 64,
            max_concurrent_fallback: 256,
            poll_timeout_ms: 50,
            pin_threads: true,
            replace_existing: false,
            blacklist_pin_dir: None,
            enable_blacklist: false,
            blacklist_max_ips: 131_072,
            blacklist_max_cidrs: 16_384,
            stats_log_interval: Some(Duration::from_secs(60)),
        }
    }

    /// Validates configuration invariants before issuing any syscalls.
    #[cfg(target_os = "linux")]
    fn validate(&self) -> io::Result<()> {
        if self.interface.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "xdp interface name must not be empty",
            ));
        }
        if self.queues.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "xdp queues must not be empty",
            ));
        }
        if self.frame_size != 2048 && self.frame_size != 4096 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "xdp frame_size must be 2048 or 4096, got {}",
                    self.frame_size
                ),
            ));
        }
        if !self.frame_count.is_power_of_two() || self.frame_count < 64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "xdp frame_count must be a power of two >= 64, got {}",
                    self.frame_count
                ),
            ));
        }
        if !self.ring_size.is_power_of_two() || self.ring_size < 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "xdp ring_size must be a power of two >= 32, got {}",
                    self.ring_size
                ),
            ));
        }
        if self.frame_count < self.ring_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "xdp frame_count ({}) must be >= ring_size ({})",
                    self.frame_count, self.ring_size
                ),
            ));
        }
        if let Some(cores) = &self.cpu_cores {
            if cores.len() != self.queues.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "xdp cpu_cores length ({}) must match queues length ({})",
                        cores.len(),
                        self.queues.len()
                    ),
                ));
            }
        }
        if self.batch_size == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "xdp batch_size must be > 0",
            ));
        }
        if matches!(self.stats_log_interval, Some(d) if d.is_zero()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "xdp stats_log_interval must be > 0",
            ));
        }
        Ok(())
    }
}

/// Thread-safe handle to the XDP kernel-space IPv4 blacklist and drop-counter maps.
#[cfg(target_os = "linux")]
#[derive(Clone)]
pub struct XdpBlacklist {
    blacklist_fd: Arc<OwnedFd>,
    blacklist_net_fd: Arc<OwnedFd>,
    drop_stats_fd: Arc<OwnedFd>,
}

#[cfg(target_os = "linux")]
impl XdpBlacklist {
    fn expire_ns(ttl_secs: i64) -> io::Result<u64> {
        if ttl_secs <= 0 {
            return Ok(0);
        }
        Ok(monotonic_now_ns()?.saturating_add((ttl_secs as u64).saturating_mul(1_000_000_000)))
    }

    /// Inserts or updates a single IPv4 address (`ttl_secs <= 0` means permanent).
    pub fn add_ipv4(&self, ip: Ipv4Addr, ttl_secs: i64) -> io::Result<()> {
        let key = ip.octets();
        let val = Self::expire_ns(ttl_secs)?.to_ne_bytes();
        bpf_map_update_bytes(self.blacklist_fd.as_raw(), &key, &val)
    }

    /// Removes a single IPv4 address from the blacklist.
    pub fn del_ipv4(&self, ip: Ipv4Addr) -> io::Result<()> {
        bpf_map_delete_bytes(self.blacklist_fd.as_raw(), &ip.octets())
    }

    /// Inserts or updates an IPv4 CIDR prefix (`ttl_secs <= 0` means permanent).
    pub fn add_ipv4_cidr(&self, net: ipnet::Ipv4Net, ttl_secs: i64) -> io::Result<()> {
        let mut key = [0u8; 8];
        key[0..4].copy_from_slice(&u32::from(net.prefix_len()).to_ne_bytes());
        key[4..8].copy_from_slice(&net.network().octets());
        let val = Self::expire_ns(ttl_secs)?.to_ne_bytes();
        bpf_map_update_bytes(self.blacklist_net_fd.as_raw(), &key, &val)
    }

    /// Removes an IPv4 CIDR prefix from the blacklist.
    pub fn del_ipv4_cidr(&self, net: ipnet::Ipv4Net) -> io::Result<()> {
        let mut key = [0u8; 8];
        key[0..4].copy_from_slice(&u32::from(net.prefix_len()).to_ne_bytes());
        key[4..8].copy_from_slice(&net.network().octets());
        bpf_map_delete_bytes(self.blacklist_net_fd.as_raw(), &key)
    }

    /// Removes all exact IP and CIDR entries from both blacklist maps.
    pub fn flush(&self) -> io::Result<()> {
        bpf_map_flush(self.blacklist_fd.as_raw(), 4)?;
        bpf_map_flush(self.blacklist_net_fd.as_raw(), 8)
    }

    /// Returns the cumulative number of UDP packets dropped by the XDP blacklist across all CPUs.
    pub fn drop_count(&self) -> io::Result<u64> {
        read_percpu_u64(self.drop_stats_fd.as_raw())
    }
}

#[cfg(target_os = "linux")]
#[derive(Default)]
struct XdpQueueStats {
    fast_hits: AtomicU64,
    fallbacks: AtomicU64,
    drops: AtomicU64,
}

/// Aggregated snapshot of `AF_XDP` transport counters across all bound queues.
#[cfg(target_os = "linux")]
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct XdpStatsSnapshot {
    /// Queries answered directly from `FastTable` on the `AF_XDP` worker thread.
    pub fast_hits: u64,
    /// Queries dispatched to the Tokio `RequestHandler` fallback path (replied over `AF_XDP`).
    pub fallbacks: u64,
    /// Frames dropped before/during reply transmission (parse/ACL/ring/fallback-cap errors).
    pub drops: u64,
    /// Cumulative kernel-space XDP blacklist drops across all CPUs, if blacklist is enabled.
    pub blacklist_drops: Option<u64>,
}

#[cfg(target_os = "linux")]
impl XdpStatsSnapshot {
    /// Computes per-interval counter deltas relative to `prev`.
    pub fn delta_since(self, prev: Self) -> Self {
        let blacklist_drops = match (self.blacklist_drops, prev.blacklist_drops) {
            (Some(cur), Some(old)) => Some(cur.saturating_sub(old)),
            (Some(cur), None) => Some(cur),
            (None, _) => None,
        };
        Self {
            fast_hits: self.fast_hits.saturating_sub(prev.fast_hits),
            fallbacks: self.fallbacks.saturating_sub(prev.fallbacks),
            drops: self.drops.saturating_sub(prev.drops),
            blacklist_drops,
        }
    }
}

/// Cloneable, lock-free handle for reading aggregated `AF_XDP` transport statistics.
#[cfg(target_os = "linux")]
#[derive(Clone)]
pub struct XdpStats {
    queues: Arc<Vec<Arc<XdpQueueStats>>>,
    blacklist: Option<XdpBlacklist>,
}

#[cfg(target_os = "linux")]
impl XdpStats {
    fn new(queue_count: usize, blacklist: Option<XdpBlacklist>) -> Self {
        let queues = (0..queue_count)
            .map(|_| Arc::new(XdpQueueStats::default()))
            .collect();
        Self {
            queues: Arc::new(queues),
            blacklist,
        }
    }

    fn queue(&self, idx: usize) -> Arc<XdpQueueStats> {
        Arc::clone(&self.queues[idx])
    }

    /// Reads the current aggregated counters across all queue workers and the optional XDP
    /// blacklist drop counter.
    pub fn snapshot(&self) -> XdpStatsSnapshot {
        let mut snap = XdpStatsSnapshot::default();
        for q in self.queues.iter() {
            snap.fast_hits = snap
                .fast_hits
                .saturating_add(q.fast_hits.load(Ordering::Relaxed));
            snap.fallbacks = snap
                .fallbacks
                .saturating_add(q.fallbacks.load(Ordering::Relaxed));
            snap.drops = snap.drops.saturating_add(q.drops.load(Ordering::Relaxed));
        }
        snap.blacklist_drops = self.blacklist.as_ref().and_then(|bl| bl.drop_count().ok());
        snap
    }
}

#[cfg(target_os = "linux")]
fn log_xdp_stats(interface: &str, stats: &XdpStats, prev: &mut XdpStatsSnapshot) {
    let cur = stats.snapshot();
    let delta = cur.delta_since(*prev);
    *prev = cur;
    match (cur.blacklist_drops, delta.blacklist_drops) {
        (Some(blacklist_drops), Some(blacklist_drops_delta)) => {
            info!(
                interface,
                fast_hits = cur.fast_hits,
                fallbacks = cur.fallbacks,
                drops = cur.drops,
                fast_hits_delta = delta.fast_hits,
                fallbacks_delta = delta.fallbacks,
                drops_delta = delta.drops,
                blacklist_drops,
                blacklist_drops_delta,
                "AF_XDP stats"
            );
        }
        _ => {
            info!(
                interface,
                fast_hits = cur.fast_hits,
                fallbacks = cur.fallbacks,
                drops = cur.drops,
                fast_hits_delta = delta.fast_hits,
                fallbacks_delta = delta.fallbacks,
                drops_delta = delta.drops,
                "AF_XDP stats"
            );
        }
    }
}

/// `AF_XDP` transport for UDP DNS serving on Linux.
///
/// Construct [`Xdp`] **before** dropping privileges so that BPF loading, XDP attachment, and
/// `AF_XDP` socket binding succeed under `CAP_NET_ADMIN` / `CAP_BPF`.
#[cfg(target_os = "linux")]
pub struct Xdp {
    config: XdpConfig,
    attachment: Arc<XdpAttachment>,
    sockets: Vec<(u32, XskSocket)>,
    fast_table: Option<Arc<FastTable>>,
    reloader: Option<FastTableReloader>,
    on_fast_hit: Option<FastPathHitCallback>,
    blacklist: Option<XdpBlacklist>,
    stats: XdpStats,
}

#[cfg(target_os = "linux")]
impl Xdp {
    /// Loads and attaches the XDP filter program and opens one `AF_XDP` socket per configured
    /// queue.
    ///
    /// Call this before dropping privileges.
    pub fn new(config: XdpConfig) -> io::Result<Self> {
        config.validate()?;

        let ifindex = if_nametoindex(&config.interface)?;
        let max_queue_id = config
            .queues
            .iter()
            .copied()
            .max()
            .expect("queues validated non-empty");
        let max_entries = max_queue_id.checked_add(1).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "xdp queue id overflow")
        })?;

        let xsk_map = create_xsk_map(max_entries, "hickory_xsks")?;
        let prepared_bl = if config.enable_blacklist || config.blacklist_pin_dir.is_some() {
            Some(prepare_blacklist_maps(
                config.blacklist_pin_dir.as_deref(),
                config.blacklist_max_ips,
                config.blacklist_max_cidrs,
            )?)
        } else {
            None
        };
        let insns = build_xdp_filter_prog_with_blacklist(
            xsk_map.as_raw(),
            XdpFilterSpec {
                port: config.port,
                ipv4_dst: config.ipv4_dst,
                ipv6_dst: config.ipv6_dst,
            },
            prepared_bl.as_ref().map(|p| BlacklistMapFds {
                blacklist_fd: p.blacklist.as_raw(),
                blacklist_net_fd: p.blacklist_net.as_raw(),
                drop_stats_fd: p.drop_stats.as_raw(),
            }),
        );
        let prog = load_xdp_prog(&insns, "hickory_xdp")?;

        let (attach_flags, link) = match config.mode {
            XdpMode::Auto => {
                match attach_xdp_mode(
                    ifindex,
                    prog.as_raw(),
                    XDP_FLAGS_DRV_MODE,
                    config.replace_existing,
                ) {
                    Ok((flags, link)) => {
                        info!(
                            interface = %config.interface,
                            attach = if link.is_some() { "bpf_link" } else { "netlink" },
                            "attached XDP program in native (drv) mode"
                        );
                        (flags, link)
                    }
                    Err(drv_err) if is_already_attached_error(&drv_err) => {
                        return Err(drv_err);
                    }
                    Err(drv_err) => {
                        warn!(
                            interface = %config.interface,
                            %drv_err,
                            "native XDP attach failed, falling back to generic (skb) mode"
                        );
                        let (flags, link) = attach_xdp_mode(
                            ifindex,
                            prog.as_raw(),
                            XDP_FLAGS_SKB_MODE,
                            config.replace_existing,
                        )?;
                        info!(
                            interface = %config.interface,
                            attach = if link.is_some() { "bpf_link" } else { "netlink" },
                            "attached XDP program in generic (skb) mode"
                        );
                        (flags, link)
                    }
                }
            }
            XdpMode::Skb => attach_xdp_mode(
                ifindex,
                prog.as_raw(),
                XDP_FLAGS_SKB_MODE,
                config.replace_existing,
            )?,
            XdpMode::Native => attach_xdp_mode(
                ifindex,
                prog.as_raw(),
                XDP_FLAGS_DRV_MODE,
                config.replace_existing,
            )?,
            XdpMode::Hw => attach_xdp_mode(
                ifindex,
                prog.as_raw(),
                XDP_FLAGS_HW_MODE,
                config.replace_existing,
            )?,
        };

        let attachment = Arc::new(XdpAttachment::new(ifindex, attach_flags, link, prog, xsk_map));

        // Only pin freshly-created blacklist maps after XDP attachment succeeded, so an EBUSY
        // fallback to pure UDP never leaves stale maps on bpffs.
        let blacklist = match prepared_bl {
            Some(prepared) => {
                prepared.commit_pins()?;
                Some(XdpBlacklist {
                    blacklist_fd: Arc::new(prepared.blacklist),
                    blacklist_net_fd: Arc::new(prepared.blacklist_net),
                    drop_stats_fd: Arc::new(prepared.drop_stats),
                })
            }
            None => None,
        };

        let bind_mode_flags = match config.socket_mode {
            XdpSocketMode::Auto => 0,
            XdpSocketMode::Copy => XDP_COPY,
            XdpSocketMode::ZeroCopy => XDP_ZEROCOPY,
        };

        let mut sockets = Vec::with_capacity(config.queues.len());
        for &queue_id in &config.queues {
            let xsk = XskSocket::open(
                ifindex,
                queue_id,
                config.frame_count,
                config.frame_size,
                config.ring_size,
                config.ring_size,
                config.ring_size,
                config.ring_size,
                bind_mode_flags,
                config.use_need_wakeup,
            )?;
            update_xsk_map(attachment.map_fd(), queue_id, xsk.fd())?;
            info!(
                interface = %config.interface,
                queue_id,
                zerocopy = xsk.is_zerocopy(),
                frame_count = config.frame_count,
                frame_size = config.frame_size,
                "bound AF_XDP socket"
            );
            sockets.push((queue_id, xsk));
        }

        info!(
            interface = %config.interface,
            port = config.port,
            flags = attachment.flags(),
            attach = if attachment.uses_bpf_link() { "bpf_link" } else { "netlink" },
            queues = ?config.queues,
            "XDP transport initialized"
        );

        let stats = XdpStats::new(sockets.len(), blacklist.clone());

        Ok(Self {
            config,
            attachment,
            sockets,
            fast_table: None,
            reloader: None,
            on_fast_hit: None,
            blacklist,
            stats,
        })
    }

    /// Returns a cloneable handle to the kernel-space IPv4 blacklist maps, if enabled.
    pub fn blacklist(&self) -> Option<XdpBlacklist> {
        self.blacklist.clone()
    }

    /// Returns a cloneable handle for reading aggregated `AF_XDP` worker statistics
    /// (`fast_hits`, `fallbacks`, `drops`, and optional `blacklist_drops`).
    pub fn stats(&self) -> XdpStats {
        self.stats.clone()
    }

    /// Returns `true` if `err` indicates that another XDP program is already attached to the
    /// interface (`EBUSY` / `AlreadyExists`).
    pub fn is_already_attached(err: &io::Error) -> bool {
        is_already_attached_error(err)
    }

    /// Overrides the pre-encoded authoritative [`FastTable`] used on the same-thread fast path.
    ///
    /// When not set, [`SealedTransport::run`] automatically snapshots eligible authoritative
    /// zones from the server's `RequestHandler` (`Catalog`).
    pub fn with_fast_table(mut self, table: Arc<FastTable>) -> Self {
        self.fast_table = Some(table);
        self
    }

    /// Attaches a hot-reload handle so live zone updates can swap the [`FastTable`] across all
    /// CPU-pinned worker threads without restarting the server.
    pub fn with_fast_table_reloader(mut self, reloader: FastTableReloader) -> Self {
        self.reloader = Some(reloader);
        self
    }

    /// Registers a non-blocking callback invoked on the worker thread for every fast-path reply
    /// (for example, pushing visit log events into a bounded channel for background syslog
    /// reporting).
    pub fn with_fast_hit_callback(mut self, callback: FastPathHitCallback) -> Self {
        self.on_fast_hit = Some(callback);
        self
    }
}

#[cfg(target_os = "linux")]
struct FallbackReply {
    addr: u64,
    req: ParsedUdpPacket,
    payload: Option<Vec<u8>>,
}

#[cfg(target_os = "linux")]
impl SealedTransport for Xdp {
    async fn run(self, cx: Arc<ServerContext<impl RequestHandler>>) -> Result<(), NetError> {
        let Self {
            config,
            attachment,
            sockets,
            fast_table,
            reloader,
            on_fast_hit,
            blacklist: _blacklist,
            stats,
        } = self;

        let reloader = match reloader {
            Some(r) => r,
            None => {
                let initial = match fast_table {
                    Some(table) => table,
                    None => cx.handler.xdp_fast_table().await.unwrap_or_default(),
                };
                FastTableReloader::new(initial)
            }
        };
        let (init_version, init_table) = reloader.current();

        info!(
            interface = %config.interface,
            fast_table_version = init_version,
            fast_table_entries = init_table.len(),
            pin_threads = config.pin_threads,
            "starting AF_XDP queue workers"
        );
        drop(init_table);

        if usize::from(cx.max_payload_size) + 70 > config.frame_size as usize {
            warn!(
                max_payload_size = cx.max_payload_size,
                frame_size = config.frame_size,
                "XDP frame_size may be too small for max EDNS reply; oversized replies will fall back"
            );
        }

        let num_cpus = thread::available_parallelism()
            .map(NonZero::get)
            .unwrap_or(1);
        let rt_handle = Handle::current();
        let (err_tx, mut err_rx) = tokio::sync::mpsc::channel::<io::Error>(sockets.len().max(1));
        let mut workers = Vec::with_capacity(sockets.len());

        for (idx, (queue_id, xsk)) in sockets.into_iter().enumerate() {
            let cpu_core = if config.pin_threads {
                Some(
                    config
                        .cpu_cores
                        .as_ref()
                        .map_or(queue_id as usize % num_cpus, |cores| cores[idx]),
                )
            } else {
                None
            };
            let cx = cx.clone();
            let reloader = reloader.clone();
            let on_fast_hit = on_fast_hit.clone();
            let config = config.clone();
            let rt_handle = rt_handle.clone();
            let err_tx = err_tx.clone();
            let queue_stats = stats.queue(idx);
            let worker_name = format!("hickory-xdp-q{queue_id}");

            let join = thread::Builder::new()
                .name(worker_name)
                .spawn(move || {
                    if let Some(cpu) = cpu_core {
                        match pin_current_thread_to_cpu(cpu) {
                            Ok(()) => info!(queue_id, cpu, "pinned AF_XDP worker thread"),
                            Err(error) => {
                                warn!(queue_id, cpu, %error, "failed to pin AF_XDP worker thread")
                            }
                        }
                    }

                    if let Err(err) = run_queue_worker(
                        queue_id,
                        xsk,
                        cx,
                        reloader,
                        on_fast_hit,
                        config,
                        rt_handle,
                        queue_stats,
                    ) {
                        error!(queue_id, %err, "AF_XDP worker exited with error");
                        let _ = err_tx.blocking_send(err);
                    }
                })
                .map_err(|err| NetError::from(format!("failed to spawn XDP worker thread: {err}")))?;

            workers.push(join);
        }
        drop(err_tx);

        // Wait until graceful shutdown or a worker fails, periodically logging aggregated stats.
        let mut stats_interval = config.stats_log_interval.map(|period| {
            let mut iv = tokio::time::interval(period);
            iv.set_missed_tick_behavior(MissedTickBehavior::Skip);
            iv
        });
        if let Some(iv) = stats_interval.as_mut() {
            iv.tick().await;
        }
        let mut prev_stats = stats.snapshot();

        let mut first_err = None;
        loop {
            tokio::select! {
                () = cx.shutdown.cancelled() => break,
                maybe_err = err_rx.recv() => {
                    if let Some(err) = maybe_err {
                        first_err = Some(err);
                        cx.shutdown.cancel();
                    }
                    break;
                }
                () = async {
                    match stats_interval.as_mut() {
                        Some(iv) => {
                            iv.tick().await;
                        }
                        None => std::future::pending().await,
                    }
                } => {
                    log_xdp_stats(&config.interface, &stats, &mut prev_stats);
                }
            }
        }

        // Wait for all dedicated queue threads to stop and return their UMEM/sockets.
        let wait_task: JoinHandle<()> = tokio::task::spawn_blocking(move || {
            for worker in workers {
                let _ = worker.join();
            }
            drop(attachment);
        });
        let _ = wait_task.await;

        if let Some(err) = first_err {
            Err(NetError::from(format!("XDP transport error: {err}")))
        } else {
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg(target_os = "linux")]
fn run_queue_worker<T: RequestHandler>(
    queue_id: u32,
    mut xsk: XskSocket,
    cx: Arc<ServerContext<T>>,
    reloader: FastTableReloader,
    on_fast_hit: Option<FastPathHitCallback>,
    config: XdpConfig,
    rt_handle: Handle,
    stats: Arc<XdpQueueStats>,
) -> io::Result<()> {
    let (mut local_table_version, mut local_table) = reloader.current();
    let frame_count = config.frame_count as usize;
    let frame_size = xsk.frame_size();
    let mut free_pool: Vec<u64> = (0..frame_count).map(|i| (i * frame_size) as u64).collect();
    let mut rx_batch = Vec::with_capacity(config.batch_size);
    let mut pending_tx: VecDeque<(u64, u32)> = VecDeque::new();
    let (reply_tx, reply_rx) = mpsc::channel::<FallbackReply>();
    let mut in_flight_fallback = 0usize;

    let max_payload = cx.max_payload_size;
    let has_nsid = cx.nsid.is_some();

    // Prime the fill ring with half the UMEM frames, leaving headroom for TX / in-flight fallback.
    let reserve_frames = config.max_concurrent_fallback.min(frame_count / 2);
    xsk.refill_fill_ring(&mut free_pool, reserve_frames);

    let mut fast_hits: u64 = 0;
    let mut fallbacks: u64 = 0;
    let mut drops: u64 = 0;

    while !cx.shutdown.is_cancelled() {
        let mut did_work = false;

        // 1. Reclaim completed TX frames into free_pool.
        if xsk.reap_completions(&mut free_pool) > 0 {
            did_work = true;
        }

        // 2. Drain any queued TX descriptors whose ring was previously full.
        let mut tx_pushed = 0usize;
        while let Some(&(addr, len)) = pending_tx.front() {
            if xsk.push_tx(addr, len) {
                pending_tx.pop_front();
                tx_pushed += 1;
            } else {
                break;
            }
        }

        // 3. Drain completed fallback replies from Tokio tasks.
        while let Ok(reply) = reply_rx.try_recv() {
            did_work = true;
            in_flight_fallback = in_flight_fallback.saturating_sub(1);
            let Some(payload) = reply.payload else {
                free_pool.push(xsk.chunk_base(reply.addr));
                continue;
            };
            let Some(frame) = xsk.frame_mut(reply.addr) else {
                free_pool.push(xsk.chunk_base(reply.addr));
                continue;
            };
            let Some(reply_len) = write_udp_reply(frame, &reply.req, &payload) else {
                free_pool.push(xsk.chunk_base(reply.addr));
                drops += 1;
                continue;
            };
            let Ok(reply_len_u32) = u32::try_from(reply_len) else {
                free_pool.push(xsk.chunk_base(reply.addr));
                drops += 1;
                continue;
            };
            if xsk.push_tx(reply.addr, reply_len_u32) {
                tx_pushed += 1;
            } else {
                pending_tx.push_back((reply.addr, reply_len_u32));
            }
        }

        // 4. Refresh FastTable pointer if a hot reload bumped the version (single atomic load).
        let current_version = reloader.version();
        if current_version != local_table_version {
            let (ver, tbl) = reloader.current();
            local_table_version = ver;
            local_table = tbl;
            debug!(
                queue_id,
                fast_table_version = local_table_version,
                fast_table_entries = local_table.len(),
                "reloaded AF_XDP FastTable"
            );
        }

        // 5. Consume RX batch and execute same-thread fast path.
        rx_batch.clear();
        let rx_count = xsk.pop_rx(&mut rx_batch, config.batch_size);
        if rx_count > 0 {
            did_work = true;
        }

        for desc in rx_batch.drain(..) {
            let base_addr = xsk.chunk_base(desc.addr);
            let umem_len = xsk.umem_len();
            let end = (desc.addr as usize).saturating_add(desc.len as usize);
            if end > umem_len {
                free_pool.push(base_addr);
                drops += 1;
                continue;
            }

            let Some(frame) = xsk.frame_slice_mut(desc.addr, desc.len) else {
                free_pool.push(base_addr);
                drops += 1;
                continue;
            };

            let Some(req) = parse_udp_packet(&frame[..desc.len as usize]) else {
                free_pool.push(base_addr);
                drops += 1;
                continue;
            };

            if sanitize_src_address(req.src_addr).is_err() {
                free_pool.push(base_addr);
                drops += 1;
                continue;
            }

            // Same-thread fast path: only when ACL allows the client IP.
            let payload_end = req.payload_offset + req.payload_len;
            if cx.access.allow(req.src_addr.ip()) {
                // Borrow query and reply buffer without extra allocation using a small copy-in of
                // the DNS query (typically 30..100 bytes) so the reply can be written directly in
                // place into the UMEM frame starting at `req.payload_offset`.
                let mut query_stack = [0u8; 512];
                let query_slice_opt = if req.payload_len <= query_stack.len() {
                    query_stack[..req.payload_len]
                        .copy_from_slice(&frame[req.payload_offset..payload_end]);
                    Some(&query_stack[..req.payload_len])
                } else {
                    None
                };

                if let Some(query_bytes) = query_slice_opt {
                    let out_slice = &mut frame[req.payload_offset..];
                    let (outcome, hit_opt) = if on_fast_hit.is_some() {
                        local_table.try_answer_with_hit(
                            query_bytes,
                            out_slice,
                            max_payload,
                            has_nsid,
                            req.src_addr.ip(),
                        )
                    } else {
                        (
                            local_table.try_answer(query_bytes, out_slice, max_payload, has_nsid),
                            None,
                        )
                    };
                    match outcome {
                        Fpo::Replied(dns_len) => {
                            let udp_len = (packet::UDP_HDR_LEN + dns_len) as u16;
                            if let Some(total_len) =
                                finalize_udp_reply(frame, &req, dns_len, udp_len)
                            {
                                fast_hits += 1;
                                if let (Some(cb), Some(hit)) = (on_fast_hit.as_ref(), hit_opt.as_ref()) {
                                    cb(hit);
                                }
                                let total_u32 = total_len as u32;
                                if xsk.push_tx(desc.addr, total_u32) {
                                    tx_pushed += 1;
                                } else {
                                    pending_tx.push_back((desc.addr, total_u32));
                                }
                            } else {
                                free_pool.push(base_addr);
                                drops += 1;
                            }
                            continue;
                        }
                        Fpo::Drop => {
                            free_pool.push(base_addr);
                            drops += 1;
                            continue;
                        }
                        Fpo::Fallback => {}
                    }
                }
            }

            // Fallback path: dispatch to Tokio runtime with bounded concurrency.
            if in_flight_fallback >= config.max_concurrent_fallback {
                free_pool.push(base_addr);
                drops += 1;
                continue;
            }

            let message = Bytes::copy_from_slice(&frame[req.payload_offset..payload_end]);
            let cx = cx.clone();
            let reply_tx = reply_tx.clone();
            let addr = desc.addr;
            in_flight_fallback += 1;
            fallbacks += 1;

            rt_handle.spawn(async move {
                let payload = cx
                    .handle_request(message, req.src_addr, Protocol::Udp)
                    .await
                    .map(|(info, reporter)| {
                        reporter.report(&info.header);
                        info.bytes
                    });
                let _ = reply_tx.send(FallbackReply { addr, req, payload });
            });
        }

        // 5. Commit and kick TX if we submitted packets or still have queued descriptors.
        if tx_pushed > 0 {
            xsk.commit_tx();
        }
        if tx_pushed > 0 || !pending_tx.is_empty() {
            xsk.kick_tx()?;
        }

        // 6. Refill Fill Ring from free pool.
        if xsk.refill_fill_ring(&mut free_pool, reserve_frames) > 0 {
            did_work = true;
        }

        // 6. Publish single-writer counters for periodic stats reporting (Relaxed, no contention).
        stats.fast_hits.store(fast_hits, Ordering::Relaxed);
        stats.fallbacks.store(fallbacks, Ordering::Relaxed);
        stats.drops.store(drops, Ordering::Relaxed);

        // 7. Sleep briefly in poll() only when idle to avoid spinning at 100% on quiet servers.
        if !did_work {
            xsk.poll_wait(!pending_tx.is_empty(), config.poll_timeout_ms)?;
        }
    }

    stats.fast_hits.store(fast_hits, Ordering::Relaxed);
    stats.fallbacks.store(fallbacks, Ordering::Relaxed);
    stats.drops.store(drops, Ordering::Relaxed);

    debug!(
        queue_id,
        fast_hits,
        fallbacks,
        drops,
        "AF_XDP worker stopping"
    );

    // Ensure no leaked frames remain when shutting down.
    Ok(())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn xdp_stats_snapshot_and_delta() {
        let stats = XdpStats::new(2, None);
        let q0 = stats.queue(0);
        let q1 = stats.queue(1);

        q0.fast_hits.store(100, Ordering::Relaxed);
        q0.fallbacks.store(5, Ordering::Relaxed);
        q0.drops.store(2, Ordering::Relaxed);
        q1.fast_hits.store(50, Ordering::Relaxed);
        q1.fallbacks.store(3, Ordering::Relaxed);
        q1.drops.store(1, Ordering::Relaxed);

        let snap1 = stats.snapshot();
        assert_eq!(snap1.fast_hits, 150);
        assert_eq!(snap1.fallbacks, 8);
        assert_eq!(snap1.drops, 3);
        assert_eq!(snap1.blacklist_drops, None);

        q0.fast_hits.store(130, Ordering::Relaxed);
        q1.drops.store(4, Ordering::Relaxed);

        let snap2 = stats.snapshot();
        let delta = snap2.delta_since(snap1);
        assert_eq!(delta.fast_hits, 30);
        assert_eq!(delta.fallbacks, 0);
        assert_eq!(delta.drops, 3);
        assert_eq!(delta.blacklist_drops, None);
    }

    #[test]
    fn xdp_stats_blacklist_delta() {
        let prev = XdpStatsSnapshot {
            fast_hits: 10,
            fallbacks: 2,
            drops: 1,
            blacklist_drops: Some(7),
        };
        let cur = XdpStatsSnapshot {
            fast_hits: 25,
            fallbacks: 4,
            drops: 1,
            blacklist_drops: Some(12),
        };
        assert_eq!(
            cur.delta_since(prev),
            XdpStatsSnapshot {
                fast_hits: 15,
                fallbacks: 2,
                drops: 0,
                blacklist_drops: Some(5),
            }
        );
    }

    #[test]
    fn xdp_config_rejects_zero_stats_interval() {
        let mut cfg = XdpConfig::new("lo", 53);
        assert_eq!(cfg.stats_log_interval, Some(Duration::from_secs(60)));
        cfg.stats_log_interval = Some(Duration::ZERO);
        assert!(cfg.validate().is_err());
        cfg.stats_log_interval = None;
        assert!(cfg.validate().is_ok());
    }
}
