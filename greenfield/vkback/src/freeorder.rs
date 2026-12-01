//! Title frees in stream order (holdfrees; TASKS "A present runs what every queue holds", way (b)).
//!
//! On the console, GPU work submitted before a free has run long before the free takes effect: a
//! queue runs what it was given in order, and a page-mapping copy is a page-table update. vkback holds a
//! queue's later work behind a remap (maporder.rs, live.rs `remap_front`) and behind unmet waits, so the
//! title can free, decommit or unmap memory that work submitted before the free still names and vkback
//! has not recorded yet ("root view over memory that is not committed", presentwait house run).
//!
//! The protocol (mirrors maporder.rs; the PE side is victory-hle `freeorder.rs`):
//! - A title free takes its stream position P: the recorder's next event sequence number at the call
//!   (victory-gpu `record::position`). Everything submitted before the free has a number below P.
//! - The renderer keeps the watermark W ([`watermark`]): every queue operation numbered below W that
//!   counts (see there) is recorded. It hands each new W to the submission thread (`queue_call`, as
//!   `maporder::release`), which publishes it ([`publish`]) once every earlier submission went to the GPU
//!   queue. umem then orders the GPU side as for any free after submitted work: sparse unbinds wait for
//!   the reader's submitted work, freed chunks are buried until its timeline passes them (umem binds.rs
//!   `bury`/`reap`).
//! - The PE side applies a free once W >= P (everything numbered below P recorded; [`wait_past`], `OP_LIVE_FREES`): umem's op, Wine's op and
//!   victory-gpu's notices together, so the memory stays committed and mapped, and its address reserved,
//!   until held work before the free is recorded.
//!
//! Reference: none on the D3D12 path (it copied title memory at record time and ran everything held at
//! each present; its only held frees were inplace.rs `HELD_FREES`, until an in-place heap went).
//!
//! Counters ([`COUNTS`], in live's stats line): W published, PE waits for W (count, us, longest).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};

/// The protocol's constants, one definition for both sides.
#[allow(dead_code)]
mod codes {
    include!("../../wine/codes.rs");
}

/// A PE wait for the watermark this long is reported loudly (live/frees.rs `report_long_wait`).
pub const LOUD_AFTER: std::time::Duration = std::time::Duration::from_millis(codes::FREES_LOUD_AFTER_MS);

/// What blocks a queue's front once `release(false)` ran: the renderer cannot record it yet.
#[derive(Clone, Debug, PartialEq)]
pub enum Block {
    /// A page-mapping copy not done yet: ours (on the console it is a page-table update).
    Remap,
    /// A fence wait not met: (fence, value).
    Fence(u64, u64),
    /// Value waits not met, by address. Met when, for each address, a label write held in a queue
    /// that counts writes a value `QueueFront::met` accepts there.
    Values(Vec<u64>),
    /// Anything else (not expected after `release`): counted as ours, so W stays at its number.
    Other,
}

/// One queue's held work as the watermark needs it.
pub struct QueueFront<'a> {
    /// The sequence number of the queue call its front item came with.
    pub seq: u64,
    pub block: Block,
    /// Fence signals held anywhere in the queue: (fence, value).
    pub signals: Vec<(u64, u64)>,
    /// Bottom-of-pipe value writes of held list parts anywhere in the queue: (address, value).
    pub writes: Vec<(u64, u64)>,
    /// For `Block::Values`: whether `value` written at `address` meets the front's wait there.
    pub met: &'a dyn Fn(u64, u64) -> bool,
}

/// The watermark: the lowest sequence number a recorded-before guarantee does not cover yet.
/// `next`: one past the last event the renderer handled.
///
/// A queue counts only while it is held for our reasons: its front is a remap, or a wait that a signal
/// or label write held in a queue that counts would meet (to a fixed point). A queue stopped at a wait
/// nothing held can meet (only the title can, later) does not hold W: on the console that queue has not
/// run what follows the wait either, and a free issued meanwhile takes effect at once. If that work later
/// reads the freed memory, that is the title's behaviour on the console too, not ours to hide. This also
/// keeps the PE side's acquire wait (a commit or map over a range with a pending free) free of a cycle:
/// W only ever waits for the remapper, never for the title.
pub fn watermark(next: u64, queues: &[QueueFront<'_>]) -> u64 {
    let mut ours: Vec<bool> = queues.iter().map(|q| matches!(q.block, Block::Remap | Block::Other)).collect();
    loop {
        let mut changed = false;
        for i in 0..queues.len() {
            if ours[i] {
                continue;
            }
            let by_ours = |f: &dyn Fn(&QueueFront<'_>) -> bool| queues.iter().zip(&ours).any(|(o, &is)| is && f(o));
            let met = match &queues[i].block {
                Block::Fence(fence, value) => by_ours(&|o| o.signals.iter().any(|&(f, v)| f == *fence && v >= *value)),
                Block::Values(addrs) => {
                    !addrs.is_empty() && addrs.iter().all(|&a| by_ours(&|o| o.writes.iter().any(|&(wa, v)| wa == a && (queues[i].met)(a, v))))
                }
                Block::Remap | Block::Other => true,
            };
            if met {
                ours[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    queues.iter().zip(&ours).filter(|(_, is)| **is).map(|(q, _)| q.seq).fold(next, u64::min)
}

#[derive(Default)]
struct Shared {
    /// Published watermark.
    w: u64,
    /// The PE waiters now: (position, since), for the renderer's report of a long wait ([`long_waiter`]).
    waiting: Vec<(u64, std::time::Instant)>,
    /// The renderer stopped (lost device, panic): every free goes at once.
    stopped: bool,
}

fn shared() -> &'static (Mutex<Shared>, Condvar) {
    static S: std::sync::OnceLock<(Mutex<Shared>, Condvar)> = std::sync::OnceLock::new();
    S.get_or_init(Default::default)
}

/// [W published, PE waits, PE wait us total, longest PE wait us].
pub static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Publishes `w` (on the submission thread, after every earlier submission went to the GPU queue).
pub fn publish(w: u64) {
    let (m, cv) = shared();
    let mut s = m.lock().unwrap_or_else(|p| p.into_inner());
    if w > s.w {
        s.w = w;
        COUNTS[0].fetch_add(1, Relaxed);
        cv.notify_all();
    }
}

/// The renderer stopped: nothing will publish again, so every free goes at once (u64::MAX).
pub fn stop() {
    let (m, cv) = shared();
    m.lock().unwrap_or_else(|p| p.into_inner()).stopped = true;
    cv.notify_all();
}

/// The published watermark after waiting up to `wait` for it to reach `p` (everything below `p` recorded) (u64::MAX once the renderer
/// stopped). The PE side's call (`OP_LIVE_FREES`).
pub fn wait_past(p: u64, wait: std::time::Duration) -> u64 {
    let (m, cv) = shared();
    let mut s = m.lock().unwrap_or_else(|p| p.into_inner());
    if s.stopped {
        return u64::MAX;
    }
    if s.w >= p || wait.is_zero() {
        return s.w;
    }
    let t0 = std::time::Instant::now();
    s.waiting.push((p, t0));
    s = cv.wait_timeout_while(s, wait, |s| s.w < p && !s.stopped).unwrap_or_else(|p| p.into_inner()).0;
    if let Some(i) = s.waiting.iter().position(|&(q, at)| q == p && at == t0) {
        s.waiting.swap_remove(i);
    }
    let us = t0.elapsed().as_micros() as u64;
    COUNTS[1].fetch_add(1, Relaxed);
    COUNTS[2].fetch_add(us, Relaxed);
    COUNTS[3].fetch_max(us, Relaxed);
    if s.stopped { u64::MAX } else { s.w }
}

/// The PE wait for the watermark (one call of [`wait_past`]; the PE side calls again until W reaches it) that
/// started first among those waiting now: (position, how long). The PE side waits in calls of up to 100 ms,
/// so a long wait shows as the position staying in the list: the renderer tracks it (live/frees.rs).
pub fn long_waiter() -> Option<u64> {
    let (m, _) = shared();
    let s = m.lock().unwrap_or_else(|p| p.into_inner());
    s.waiting.iter().map(|w| w.0).min()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ge(_: u64, _: u64) -> bool {
        true
    }

    fn q(seq: u64, block: Block, signals: Vec<(u64, u64)>, writes: Vec<(u64, u64)>) -> QueueFront<'static> {
        QueueFront { seq, block, signals, writes, met: &ge }
    }

    #[test]
    fn nothing_held_is_everything_handled() {
        assert_eq!(watermark(100, &[]), 100);
    }

    #[test]
    fn a_remap_holds_the_watermark_at_its_queue_call() {
        assert_eq!(watermark(100, &[q(40, Block::Remap, vec![], vec![])]), 40);
    }

    /// The cycle: a queue stopped at a wait only the title can meet must not hold W, or a title thread
    /// waiting for a free (acquire over its range) would wait for itself.
    #[test]
    fn a_wait_only_the_title_can_meet_does_not_hold_the_watermark() {
        let title = q(10, Block::Fence(7, 3), vec![], vec![]);
        assert_eq!(watermark(100, &[title]), 100);
        let title = q(10, Block::Values(vec![0x1000]), vec![], vec![]);
        assert_eq!(watermark(100, &[title, q(50, Block::Remap, vec![], vec![])]), 50);
    }

    #[test]
    fn a_wait_met_by_a_signal_behind_a_remap_holds_the_watermark() {
        let remap = q(30, Block::Remap, vec![(7, 3)], vec![]);
        let waits = q(10, Block::Fence(7, 3), vec![], vec![]);
        assert_eq!(watermark(100, &[remap, waits]), 10);
        // A signal of a lower value does not meet it.
        let remap = q(30, Block::Remap, vec![(7, 2)], vec![]);
        let waits = q(10, Block::Fence(7, 3), vec![], vec![]);
        assert_eq!(watermark(100, &[remap, waits]), 30);
    }

    #[test]
    fn ours_reaches_through_chains() {
        // c waits for b's signal, b waits for a's signal, a is behind a remap.
        let a = q(30, Block::Remap, vec![(1, 1)], vec![]);
        let b = q(20, Block::Fence(1, 1), vec![(2, 1)], vec![]);
        let c = q(5, Block::Fence(2, 1), vec![], vec![]);
        assert_eq!(watermark(100, &[c, b, a]), 5);
        // A signal held behind a title-only wait does not make another queue ours.
        let t = q(30, Block::Fence(9, 9), vec![(1, 1)], vec![]);
        let b = q(20, Block::Fence(1, 1), vec![], vec![]);
        assert_eq!(watermark(100, &[t, b]), 100);
    }

    #[test]
    fn a_value_wait_is_met_by_a_held_label_write_it_accepts() {
        fn eq5(_: u64, v: u64) -> bool {
            v == 5
        }
        let remap = q(30, Block::Remap, vec![], vec![(0x1000, 5)]);
        let w = QueueFront { seq: 12, block: Block::Values(vec![0x1000]), signals: vec![], writes: vec![], met: &eq5 };
        assert_eq!(watermark(100, &[remap, w]), 12);
        let remap = q(30, Block::Remap, vec![], vec![(0x1000, 4)]);
        let w = QueueFront { seq: 12, block: Block::Values(vec![0x1000]), signals: vec![], writes: vec![], met: &eq5 };
        assert_eq!(watermark(100, &[remap, w]), 30);
    }

    #[test]
    fn the_wait_returns_once_published_past_or_stopped() {
        // Shared state: one test drives it start to end.
        publish(5);
        assert_eq!(wait_past(4, std::time::Duration::ZERO), 5);
        // W == P: everything below the free's position is recorded, so it may go (the title may submit
        // nothing more until it does: the boot hang of holdfrees-vvl, W stood at P).
        assert_eq!(wait_past(5, std::time::Duration::from_secs(5)), 5);
        let h = std::thread::spawn(|| wait_past(9, std::time::Duration::from_secs(5)));
        std::thread::sleep(std::time::Duration::from_millis(20));
        publish(9);
        assert_eq!(h.join().unwrap(), 9);
        stop();
        assert_eq!(wait_past(1 << 40, std::time::Duration::from_secs(5)), u64::MAX);
    }
}
