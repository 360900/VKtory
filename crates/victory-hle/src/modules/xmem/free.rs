//! The title's `VirtualFree` (held in stream order for GPU memory umem backs, freeorder.rs) and the
//! reservations committed whole that it decommits by zeroing (split from xmem.rs).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex, MutexGuard};

use windows_sys::Win32::System::Memory::{MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, VirtualFree};
use windows_sys::core::BOOL;

use super::on_wine;
use crate::modules::{freeorder, umem};

/// `VICTORY_INPLACE_COMMIT=1`, under Wine: a reservation of the title's
/// (not of 64 KiB pages) is committed whole and read-write at once, and a
/// decommit of the title's inside it zeroes the pages instead
/// ([`title_virtual_free`]). The host's import of memory into the card
/// (`victory_gpu::inplace`, `VICTORY_INPLACE`) takes only memory that is
/// one read-write host mapping and stays so: title memory outside buffers
/// that reaches across what the title committed piecewise (1.4 GB of 3.6 GB
/// in run live-avatar3) then can be in place too, and a decommit never
/// changes a page under a heap. Under Wine a commit costs nothing until the
/// page is touched; what the title commits later is committed already and
/// reads zeros, as it would. Off by default.
///
/// shortcut: the title's later commits with a protection other than
/// read-write still change it (and split the host mapping: such memory is
/// not put in place).
pub(super) fn commit_whole() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| on_wine() && (umem::enabled() || std::env::var("VICTORY_INPLACE_COMMIT").is_ok_and(|v| v.trim() == "1")));
    *ON
}

/// The reservations [`commit_whole`] committed: base, bytes.
pub(super) fn committed_whole() -> MutexGuard<'static, BTreeMap<usize, usize>> {
    static WHOLE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
    WHOLE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's own `VirtualFree`. A release of GPU memory umem backs is held in stream order
/// (freeorder.rs): it takes effect, whole, once the GPU work submitted before it is recorded; the title
/// is told it succeeded at once (the release is as good as made: the address is not the title's any more).
pub(super) extern "system" fn title_virtual_free(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    if kind & MEM_RELEASE != 0
        && kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0
        && let Some(len) = umem::block_len(address as usize)
    {
        let at = address as usize;
        freeorder::release(freeorder::Kind::Release, at, len, move || {
            if title_virtual_free_now(at as *mut c_void, size, kind) == 0 {
                tracing::warn!(at = format_args!("{at:#x}"), size, kind = format_args!("{kind:#x}"), error = %std::io::Error::last_os_error(), "a release held in stream order failed when made");
            }
        });
        return 1;
    }
    title_virtual_free_now(address, size, kind)
}

const MEM_COALESCE_PLACEHOLDERS: u32 = 1;

/// [`title_virtual_free`] as it takes effect. What the GPU side noted of the memory goes first: the
/// address may be other memory's the moment it is free.
fn title_virtual_free_now(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    // Splitting and joining placeholders changes nothing they show.
    const MEM_DECOMMIT: u32 = 0x4000;
    // In a reservation committed whole: a decommit zeroes the pages, as
    // committing them again would show them; a release forgets it.
    if commit_whole() && kind & (MEM_DECOMMIT | MEM_RELEASE) != 0 {
        let at = address as usize;
        let mut whole = committed_whole();
        let found = whole.range(..=at).next_back().map(|(&base, &bytes)| (base, bytes)).filter(|&(base, bytes)| at < base + bytes);
        if let Some((base, bytes)) = found {
            if kind & MEM_RELEASE != 0 {
                whole.remove(&base);
                umem::free_range(base, 0, true);
            } else {
                let end = if size == 0 { base + bytes } else { at.saturating_add(size).min(base + bytes) };
                drop(whole);
                // In stream order (freeorder.rs): the pages keep their bytes for GPU work submitted
                // before the decommit; a commit there again waits for the zeroing (`XMemVirtualAlloc`).
                freeorder::release(freeorder::Kind::Zero, at, end - at, move || {
                    // SAFETY: committed read-write memory of the title's, which it gave up; the range
                    // stays committed (whole) until the reservation is released, and a release of it
                    // is queued behind this zeroing.
                    unsafe { std::ptr::write_bytes(at as *mut u8, 0, end - at) };
                });
                return 1;
            }
        }
    }
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        if kind & MEM_RELEASE != 0 {
            // A reservation umem backs from its commit at once (`XMemVirtualAlloc` with
            // MEM_COMMIT, e.g. `XMemAllocDefault`'s GPU memory types) gives its buffer object back;
            // nothing for other addresses (`free_range` looks up blocks by their start).
            umem::free_range(address as usize, 0, true);
        }
        victory_gpu::title_memory_freed(address as usize, size);
    }
    // SAFETY: the title's own arguments.
    unsafe { VirtualFree(address, size, kind) }
}
