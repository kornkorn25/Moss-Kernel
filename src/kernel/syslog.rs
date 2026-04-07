//! Syslog syscall (0x74) and kernel syscall ring-buffer.
//!
//! # Level 3
//! Every invocation of `sys_syslog` emits the number of the *previous* syscall
//! made by the calling task to the kernel log via `log::info!`.
//!
//! # Level 4
//! Every dispatched syscall is appended to a global ring-buffer
//! (`SYSCALL_LOG`).  When the buffer is full the oldest entry is silently
//! dropped to make room for the new one, keeping memory usage bounded.
//!
//! When `dmesg` calls `syslog(3, buf, len)` (SYSLOG_ACTION_READ_ALL) the
//! formatted contents of the ring-buffer are copied into the supplied
//! user-space buffer so that `dmesg` can print them.
//!
//! When `dmesg` calls `syslog(10, NULL, 0)` (SYSLOG_ACTION_SIZE_BUFFER) we
//! return an upper-bound on the number of bytes the formatted history would
//! occupy so that `dmesg` can allocate an appropriately-sized buffer.

use crate::memory::uaccess::copy_to_user_slice;
use crate::sync::SpinLock;
use alloc::collections::VecDeque;
use alloc::string::String;
use core::fmt::Write as _;
use libkernel::{
    error::Result,
    memory::address::UA,
};

// ---------------------------------------------------------------------------
// Ring-buffer constants
// ---------------------------------------------------------------------------

/// Maximum number of syscall records kept in the ring-buffer.  When the buffer
/// is full the oldest entry is evicted before the new one is pushed (classic
/// ring-buffer / circular-log semantics).
const LOG_CAPACITY: usize = 256;

/// Approximate maximum number of bytes one formatted log line can occupy.
/// Used to give `dmesg` a safe upper-bound for its read buffer.
const MAX_LINE_LEN: usize = 40;

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

/// A single record stored in the syscall ring-buffer.
#[derive(Clone, Copy)]
pub struct SyscallEntry {
    /// Linux AArch64 syscall number (from register x8).
    pub nr: u32,
    /// PID (thread-group ID) of the task that issued the call.
    pub pid: u32,
}

// ---------------------------------------------------------------------------
// Global ring-buffer
// ---------------------------------------------------------------------------

/// Global syscall ring-buffer protected by an IRQ-safe spinlock.
///
/// The inner `Option` lets us defer heap allocation until after the kernel
/// allocator has been fully initialised while still allowing a `const`-
/// initialised static.
static SYSCALL_LOG: SpinLock<Option<VecDeque<SyscallEntry>>> = SpinLock::new(None);

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Record a syscall in the global ring-buffer.
///
/// This is called by the syscall dispatcher for every incoming syscall so that
/// the history is always up-to-date.  If the buffer has not yet been allocated
/// it is initialised here (lazy, allocation-safe init).
pub fn record_syscall(nr: u32, pid: u32) {
    let mut guard = SYSCALL_LOG.lock_save_irq();

    let log = guard.get_or_insert_with(|| VecDeque::with_capacity(LOG_CAPACITY));

    // Evict the oldest entry when the buffer is full (ring-buffer semantics).
    if log.len() >= LOG_CAPACITY {
        log.pop_front();
    }

    log.push_back(SyscallEntry { nr, pid });
}

/// `syslog(2)` syscall handler (Linux syscall number 0x74).
///
/// `cmd`      – syslog action type (see Linux `include/linux/syslog.h`)
/// `buf`      – user-space destination buffer (may be null for some commands)
/// `len`      – size of the destination buffer in bytes
/// `prev_nr`  – syscall number recorded for the calling task *before* this
///              syslog call (used by Level 3)
pub async fn sys_syslog(cmd: i32, buf: UA, len: usize, prev_nr: u32) -> Result<usize> {
    // -----------------------------------------------------------------------
    // Level 3: always print the previous syscall number to the kernel log.
    // -----------------------------------------------------------------------
    log::info!(
        "[syslog] cmd={} | previous syscall for this task: 0x{:03x}",
        cmd,
        prev_nr
    );

    // -----------------------------------------------------------------------
    // Level 4: serve dmesg requests from the ring-buffer.
    // -----------------------------------------------------------------------
    match cmd {
        // SYSLOG_ACTION_READ_ALL (3): copy the formatted history into the
        // caller-supplied user-space buffer.
        3 => {
            if buf.value() == 0 || len == 0 {
                return Ok(0);
            }

            let history = format_syscall_history();
            let bytes = history.as_bytes();
            let copy_len = core::cmp::min(bytes.len(), len);

            if copy_len > 0 {
                copy_to_user_slice(&bytes[..copy_len], buf).await?;
            }

            Ok(copy_len)
        }

        // SYSLOG_ACTION_SIZE_BUFFER (10): return the size of the data that a
        // READ_ALL call would return, so that the caller can size its buffer.
        10 => Ok(estimate_history_size()),

        // All other commands are silently treated as no-ops and return 0.
        _ => Ok(0),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build a human-readable string from the current ring-buffer contents.
///
/// Each line has the form:
/// ```text
/// [MOSS] pid=<pid> syscall=0x<nr>
/// ```
fn format_syscall_history() -> String {
    let mut out = String::new();

    let guard = SYSCALL_LOG.lock_save_irq();
    if let Some(log) = guard.as_ref() {
        for entry in log.iter() {
            // Ignore write errors – we are writing into an in-memory String
            // which only fails on OOM, which would be caught elsewhere.
            let _ = writeln!(out, "[MOSS] pid={} syscall=0x{:03x}", entry.pid, entry.nr);
        }
    }

    out
}

/// Return a conservative upper-bound on the byte size of the formatted history.
///
/// Used to satisfy `SYSLOG_ACTION_SIZE_BUFFER` without actually building the
/// full string.
fn estimate_history_size() -> usize {
    let count = SYSCALL_LOG
        .lock_save_irq()
        .as_ref()
        .map_or(0, |l| l.len());

    count * MAX_LINE_LEN
}