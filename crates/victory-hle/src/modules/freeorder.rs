//! Title frees in stream order, the PE side (vkback freeorder.rs holds the protocol and the watermark;
//! victory-gpu `stream_position`, `frees_watermark` and `flush_events` reach the recorder and vkback-unix).
//!
//! On the console, GPU work submitted before a free has run long before the free takes effect. vkback
//! records a queue's work later than the title submits it (it holds work behind page-mapping copies and
//! unmet waits, and runs behind the title anyway), so a free that took effect at the title's call could
//! take memory from work submitted before it ("root view over memory that is not committed").
//!
//! - [`release`]: a title free (victory-hle: a umem allocation released, a commit-whole decommit's
//!   zeroing, a page pool allocation given back) is kept, whole (umem's op, Wine's op, the watch notices),
//!   with its stream position P (the recorder's next event number), and applied by the `vkback-frees`
//!   thread once vkback's watermark W reaches P. Until then the memory stays committed and mapped and its
//!   address reserved. A free with nothing before it unrecorded is applied at once.
//! - [`acquire`]: a title call that takes a range back (a commit or map at an address it names) first
//!   waits for pending frees over that range. Called with no xmem lock held: vkback's watermark may wait
//!   for the remapper, which takes xmem's physical lock (`map_alias`).
//! - [`settle`]: a title CPU remap of physical pages (`XMemMapPhysicalPages*`) unmaps and maps at the same
//!   address in one call, so its unmap cannot wait apart from its map: the call itself waits until W
//!   reaches its position, when the range shows anything. Also called with no xmem lock held.
//!
//! W never waits for the title: a queue stopped at a wait only the title can meet does not hold it
//! (vkback freeorder.rs `watermark`), so these waits cannot form a cycle with the title. A wait past
//! [`LOUD_AFTER`] is logged loudly (its own kind) and goes on: applying a free early would be the bug
//! this module exists for.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// A wait for the watermark this long is logged loudly (rule 32: an observation, the console has no
/// such bound; nothing is applied early). One value for both sides (codes.rs).
pub const LOUD_AFTER: Duration = Duration::from_millis(super::umem::FREES_LOUD_AFTER_MS);

/// What a free is (counters, log lines).
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// A umem allocation released (`VirtualFree` MEM_RELEASE).
    Release = 0,
    /// A decommit inside a reservation committed whole: its pages zeroed.
    Zero = 1,
    /// A page pool allocation given back (its last page freed and unmapped).
    PoolFree = 2,
}
const KINDS: usize = 3;

struct Pending {
    p: u64,
    at: usize,
    len: usize,
    kind: Kind,
    since: Instant,
    loud: bool,
    job: Box<dyn FnOnce() + Send>,
}

#[derive(Default)]
struct State {
    queue: VecDeque<Pending>,
    /// Frees taken off `queue` and running now (an acquire over their range waits for them too).
    running: Vec<(usize, usize)>,
}

fn state() -> &'static (Mutex<State>, Condvar) {
    static S: std::sync::OnceLock<(Mutex<State>, Condvar)> = std::sync::OnceLock::new();
    S.get_or_init(Default::default)
}

fn lock() -> std::sync::MutexGuard<'static, State> {
    state().0.lock().unwrap_or_else(|p| p.into_inner())
}

/// Per kind: frees applied at once, frees deferred; then [longest deferral us, acquire waits, acquire wait
/// us, longest acquire wait us, settle waits, settle wait us, longest settle wait us, waits past
/// LOUD_AFTER].
static AT_ONCE: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static DEFERRED: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

fn overlaps(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

/// The watermark, after waiting up to `wait_ms` for it to reach `p` (everything below `p` recorded) (u64::MAX: no renderer, frees go now).
fn watermark(p: u64, wait_ms: u64) -> u64 {
    victory_gpu::frees_watermark(p, wait_ms)
}

/// A title free of `[at, at + len)`: `job` does it, now or once the work submitted before it is recorded.
pub fn release(kind: Kind, at: usize, len: usize, job: impl FnOnce() + Send + 'static) {
    let p = victory_gpu::stream_position();
    let mut st = lock();
    if st.queue.is_empty() && watermark(p, 0) >= p {
        drop(st);
        AT_ONCE[kind as usize].fetch_add(1, Relaxed);
        job();
        return;
    }
    DEFERRED[kind as usize].fetch_add(1, Relaxed);
    st.queue.push_back(Pending { p, at, len, kind, since: Instant::now(), loud: false, job: Box::new(job) });
    drop(st);
    start_drain();
    state().1.notify_all();
}

/// A title call takes `[at, at + len)` back: pending frees over it are applied first (waiting for them).
/// No xmem lock may be held.
pub fn acquire(at: usize, len: usize) {
    let hit = |st: &State| st.queue.iter().any(|q| overlaps((q.at, q.len), (at, len))) || st.running.iter().any(|&r| overlaps(r, (at, len)));
    let mut st = lock();
    if !hit(&st) {
        return;
    }
    drop(st);
    // What the renderer needs to pass them may still sit in the event buffer.
    victory_gpu::flush_events();
    let t0 = Instant::now();
    let mut loud = false;
    st = lock();
    while hit(&st) {
        st = state().1.wait_timeout(st, Duration::from_millis(100)).unwrap_or_else(|p| p.into_inner()).0;
        if !loud && t0.elapsed() > LOUD_AFTER {
            loud = true;
            COUNTS[7].fetch_add(1, Relaxed);
            let first = st.queue.front().map(|q| (q.p, q.kind));
            crate::loud::fail("freeorder: a title call waits for a free held behind earlier GPU work", || {
                format!("range {at:#x}+{len:#x}, waiting {:.1} s, oldest pending free (position, kind) {first:?}", t0.elapsed().as_secs_f64())
            });
        }
    }
    drop(st);
    let us = t0.elapsed().as_micros() as u64;
    COUNTS[1].fetch_add(1, Relaxed);
    COUNTS[2].fetch_add(us, Relaxed);
    COUNTS[3].fetch_max(us, Relaxed);
}

/// A title CPU remap at `[at, at + len)` (which shows something now): waits until the work submitted
/// before the call is recorded. No xmem lock may be held.
pub fn settle(at: usize, len: usize) {
    let p = victory_gpu::stream_position();
    if watermark(p, 0) >= p {
        return;
    }
    victory_gpu::flush_events();
    let t0 = Instant::now();
    let mut loud = false;
    while watermark(p, 100) < p {
        if !loud && t0.elapsed() > LOUD_AFTER {
            loud = true;
            COUNTS[7].fetch_add(1, Relaxed);
            crate::loud::fail("freeorder: a title page remap waits for earlier GPU work held behind a remap or a wait", || {
                format!("range {at:#x}+{len:#x}, position {p}, waiting {:.1} s", t0.elapsed().as_secs_f64())
            });
        }
    }
    let us = t0.elapsed().as_micros() as u64;
    COUNTS[4].fetch_add(1, Relaxed);
    COUNTS[5].fetch_add(us, Relaxed);
    COUNTS[6].fetch_max(us, Relaxed);
}

fn start_drain() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("vkback-frees".into()).spawn(drain) {
            // Rule 36: no second path; nothing would ever apply a deferred free.
            panic!("freeorder: no thread for deferred frees: {e}");
        }
    });
}

/// Applies pending frees in order as the watermark reaches them.
fn drain() {
    loop {
        let mut st = lock();
        while st.queue.is_empty() {
            st = state().1.wait(st).unwrap_or_else(|p| p.into_inner());
        }
        let p = st.queue[0].p;
        drop(st);
        let mut w = watermark(p, 20);
        if w < p {
            // The events before it may be in the buffer while the title submits nothing.
            victory_gpu::flush_events();
            w = watermark(p, 30);
        }
        let mut st = lock();
        let mut due = vec![];
        while st.queue.front().is_some_and(|q| q.p <= w) {
            let q = st.queue.pop_front().unwrap();
            st.running.push((q.at, q.len));
            due.push(q);
        }
        if let Some(q) = st.queue.front_mut()
            && !q.loud
            && q.since.elapsed() > LOUD_AFTER
        {
            q.loud = true;
            COUNTS[7].fetch_add(1, Relaxed);
            let (kind, at, len, pos, waited) = (q.kind, q.at, q.len, q.p, q.since.elapsed());
            crate::loud::fail("freeorder: a title free is held behind earlier GPU work for long", || {
                format!("{kind:?} {at:#x}+{len:#x}, position {pos}, watermark {w}, held {:.1} s", waited.as_secs_f64())
            });
        }
        drop(st);
        for q in due {
            COUNTS[0].fetch_max(q.since.elapsed().as_micros() as u64, Relaxed);
            (q.job)();
            let mut st = lock();
            if let Some(i) = st.running.iter().position(|&r| r == (q.at, q.len)) {
                st.running.swap_remove(i);
            }
            drop(st);
            state().1.notify_all();
        }
    }
}

/// The stats line's part (victory-hle's umem summary).
pub fn report() -> String {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let per = |a: &[AtomicU64; KINDS]| a.iter().map(|x| x.load(Relaxed).to_string()).collect::<Vec<_>>().join("/");
    format!(
        "frees in stream order (release/zero/pool): at once {}, deferred {} (pending {}, longest {:.1} ms); acquire waits {} ({:.1} ms, longest {:.1} ms); remap settle waits {} ({:.1} ms, longest {:.1} ms); waits past {} ms {}",
        per(&AT_ONCE),
        per(&DEFERRED),
        lock().queue.len(),
        c(0) as f64 / 1e3,
        c(1),
        c(2) as f64 / 1e3,
        c(3) as f64 / 1e3,
        c(4),
        c(5) as f64 / 1e3,
        c(6) as f64 / 1e3,
        LOUD_AFTER.as_millis(),
        c(7)
    )
}
