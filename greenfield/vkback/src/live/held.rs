//! What queues hold behind waits (victory-gpu `queue::Held`, `queue::release_held`), and what a present
//! runs of it. Moved out of live.rs (rule 4) when the present stopped running everything held.
//!
//! A present is a queue operation on the console: it shows the work its own queue was given before it, and
//! does not flush other queues or break their waits. victory-gpu's present ran everything every queue held,
//! whatever it waited for (`queue::present`: `release_held(forces())`, "shortcut: ... a wait is not kept
//! across frames"; trustno1 5bcfa84c6 kept another queue's wait across one present). Here a present runs
//! its own queue's held items and, transitively, the held signals and value writes their unmet waits wait
//! for ([`present_needs`]); every other queue keeps its waits and page-mapping copies across the present.
//! The safety net instead of the flush: a wait that stands at its queue's front for [`HELD_LIMIT`] runs
//! anyway, loudly and counted (rule 32), and a released remap the remapper has not finished after
//! `maporder::WAIT_LIMIT` is given up, as the present's wait gave it up.

use super::*;
use std::time::{Duration, Instant};

/// A list's wait for a memory value (`WaitValue`, `WaitValue64`), as victory-gpu's `ValueWait`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ValueWait {
    pub(super) address: u64,
    pub(super) op: u32,
    pub(super) value: u64,
    pub(super) wide: bool,
}

impl ValueWait {
    /// victory-gpu `ValueWait::holds_for`: comparison codes 1 never .. 7 greater-or-equal, any
    /// other code counts as met.
    pub(super) fn holds_for(&self, v: u64) -> bool {
        let (v, r) = if self.wide { (v, self.value) } else { (v & 0xFFFF_FFFF, self.value & 0xFFFF_FFFF) };
        match self.op {
            1 => false,
            2 => v < r,
            3 => v == r,
            4 => v <= r,
            5 => v > r,
            6 => v != r,
            7 => v >= r,
            _ => true,
        }
    }
}

/// What a queue holds behind a wait not yet met (victory-gpu `queue::Held`): parts of lists cut at
/// their value waits, signals and fence waits, in the order the queue was given them. `seq`: the event
/// number of the queue call each came with (the stream position title frees are ordered against, freeorder.rs).
pub(super) enum Held {
    Part { list: u64, src: std::sync::Arc<Vec<Rec>>, cut: Cut, gate: Vec<ValueWait>, seq: u64 },
    Signal { fence: u64, value: u64, seq: u64 },
    Wait { fence: u64, value: u64, seq: u64 },
    /// A page-mapping copy (`CopyPageMappingsBatchX`) by its event number: a queue operation on the
    /// console, applied once the queue gets there (maporder.rs).
    /// `released`: handed to the submission thread to release (when, and the renderer's own time
    /// for it); from then on the queue waits until the remapper is done.
    Remap { seq: u64, released: Option<Instant> },
}

/// How long a wait may stand at its queue's front, unmet, before the queue runs on anyway (the safety net;
/// an error path: loud, the first 16 in full, counted in the stats line; rule 32). Our own constant, not the
/// console's (rule 32b): the console just waits, for as long as it takes. Any hit in a normal run is a
/// finding to report (which wait, why it was not met), never a reason to tune this. It exists because a wait our side
/// misjudges (a value we cannot see written, a signal that never comes) would otherwise stop its queue, and a
/// title waiting on that queue's fence, for good. 1 s: far above the waits the title keeps across frames
/// (one to a few frames), below the texture sweep's shortest idle time (residency.rs `let_go_from`, 1.5 s), so
/// a held part never outlives the textures it names through the sweep. Not proven yet that no title wait
/// legitimately lasts longer; the counter says whether it ever fires.
const HELD_LIMIT: Duration = Duration::from_secs(1);

/// What presents left held and what the safety net ran (the stats line).
#[derive(Default)]
pub(super) struct HeldStats {
    /// Submissions held behind waits.
    pub(super) holds: u64,
    /// Presents after which other queues kept held work.
    pub(super) kept: u64,
    /// Waits the shown frame depends on that no held work meets, run unmet at a present: [fence, value].
    pub(super) dep_forced: [u64; 2],
    /// Waits run unmet after `HELD_LIMIT` at their queue's front (the safety net).
    pub(super) overdue: u64,
    /// The longest a queue's front stood before it moved.
    pub(super) longest: Duration,
    /// When each queue's front started to stand (its wait not met, or its remap not done).
    since: HashMap<u64, Instant>,
}

impl HeldStats {
    pub(super) fn report(&self) -> String {
        format!(
            "submissions held behind waits {}, presents that left other queues' held work held {}, waits the shown frame depends on run unmet at a present: fence {} value {} (nothing held meets them), waits run unmet after {} s at their queue's front {}, longest a queue stood {:.1} ms",
            self.holds,
            self.kept,
            self.dep_forced[0],
            self.dep_forced[1],
            HELD_LIMIT.as_secs(),
            self.overdue,
            self.longest.as_secs_f64() * 1e3
        )
    }
}

/// One held item as the present's dependency walk sees it ([`present_needs`]).
#[derive(Default, Clone, Debug)]
pub(super) struct Step {
    /// A fence wait not met yet (fence, value).
    pub(super) fence: Option<(u64, u64)>,
    /// Value waits not met yet.
    pub(super) values: Vec<ValueWait>,
    /// A queue signal (fence, value).
    pub(super) signal: Option<(u64, u64)>,
    /// Bottom-of-pipe value writes (address, value).
    pub(super) writes: Vec<(u64, u64)>,
}

/// What the present on `queue` needs run first: per queue, how many of its front items. That is all its own
/// held items (the frame it shows was given to the queue before the present), and, transitively, every
/// other queue up to the first held signal an unmet fence wait waits for, or the first held part whose
/// value write meets an unmet value wait. Second: how many unmet waits in there no held item meets (the
/// value or signal comes from work not given yet, or from the CPU).
pub(super) fn present_needs(steps: &HashMap<u64, Vec<Step>>, queue: u64) -> (HashMap<u64, usize>, u64) {
    let mut need: HashMap<u64, usize> = HashMap::default();
    let mut scanned: HashMap<u64, usize> = HashMap::default();
    let mut unmet = 0;
    if let Some(s) = steps.get(&queue).filter(|s| !s.is_empty()) {
        need.insert(queue, s.len());
    }
    loop {
        let mut todo: Vec<(u64, usize, usize)> = need
            .iter()
            .filter_map(|(&q, &n)| {
                let from = scanned.get(&q).copied().unwrap_or(0);
                (from < n).then_some((q, from, n))
            })
            .collect();
        if todo.is_empty() {
            break;
        }
        todo.sort_unstable();
        for (q, from, n) in todo {
            scanned.insert(q, n);
            for i in from..n {
                let st = &steps[&q][i];
                let mut meets: Vec<Box<dyn Fn(&Step) -> bool + '_>> = vec![];
                if let Some((f, v)) = st.fence {
                    meets.push(Box::new(move |s: &Step| s.signal.is_some_and(|(sf, sv)| sf == f && sv >= v)));
                }
                for w in &st.values {
                    meets.push(Box::new(move |s: &Step| s.writes.iter().any(|&(a, x)| a == w.address && w.holds_for(x))));
                }
                for m in meets {
                    // An earlier item of the same queue runs first anyway.
                    let mut found = steps[&q][..i].iter().any(&m);
                    for (&r, rs) in steps {
                        if r == q {
                            continue;
                        }
                        if let Some(j) = rs.iter().position(&m) {
                            found = true;
                            let e = need.entry(r).or_insert(0);
                            *e = (*e).max(j + 1);
                        }
                    }
                    if !found {
                        unmet += 1;
                    }
                }
            }
        }
    }
    (need, unmet)
}

impl Live {
    /// The remap at the front of `queue` (everything the queue was given before it is recorded and
    /// handed to the submission thread). A deferred one (maporder.rs) is released on the submission
    /// thread right after those submissions went to the GPU queue (so umem's bind flush waits for
    /// them), and the queue holds everything after it until the remapper is done: the console's order
    /// (40d8ca511). The renderer goes on with other queues meanwhile (not ordered against it on the
    /// console either); signals behind it, and other queues' waits on them, come after it. `block` (a
    /// present whose frame depends on this queue): waits for it. A released remap not done after
    /// `maporder::WAIT_LIMIT` is given up either way (loud). Whether it is done (popped).
    fn remap_front(&mut self, queue: u64, block: bool) -> bool {
        let Some(&Held::Remap { seq, released }) = self.held.get(&queue).and_then(|h| h.front()) else { return true };
        match released {
            None if crate::maporder::is_deferred(seq) => {
                let t0 = crate::tick::Tick::now();
                crate::lat::ev("rmhand", seq, 0);
                self.be.queue_call(Box::new(move || crate::maporder::release(seq)));
                self.be.pf("live: remap in queue order: handed to the submission thread", t0);
                if let Some(Held::Remap { released, .. }) = self.held.get_mut(&queue).and_then(|h| h.front_mut()) {
                    *released = Some(Instant::now());
                }
                return self.remap_front(queue, block);
            }
            None => {}
            Some(at) => {
                if !crate::maporder::is_done(seq) {
                    let mapped = if block {
                        let t0 = crate::tick::Tick::now();
                        let ok = crate::maporder::wait_done(seq);
                        self.be.pf("live: remap in queue order: present waits for the remapper", t0);
                        ok
                    } else if at.elapsed() >= crate::maporder::WAIT_LIMIT {
                        crate::maporder::given_up();
                        false
                    } else {
                        return false;
                    };
                    if !mapped {
                        let (stood, frame) = (at.elapsed().as_secs_f64() * 1e3, self.stats.presents);
                        umem::loud::fail("vkback live: a page-mapping copy was not done in time; its queue goes on without it (map-order)", || format!("remap {seq} of queue {queue:#x}, released {stood:.0} ms ago (limit {} s, our own), at present {frame}, waited at a present: {block}", crate::maporder::WAIT_LIMIT.as_secs()));
                    }
                }
                let took = at.elapsed();
                crate::lat::ev("remap", seq, took.as_micros() as u64);
                crate::maporder::finished(took, |l| (self.log)(&format!("vkback live: page-mapping copy {seq} of queue {queue:#x}: {l}")));
            }
        }
        self.held.get_mut(&queue).and_then(|h| h.pop_front());
        crate::maporder::reached(seq);
        true
    }

    /// Runs what queues hold as far as it can (the renderer's idle tick and the end of each batch: a remap
    /// may be done, or a value written, while no event that releases comes, e.g. the title waits for a
    /// fence behind it).
    pub fn poll_held(&mut self) {
        if !self.held.is_empty() {
            self.release(None);
        }
        self.frees_tick();
    }

    pub(super) fn signal_now(&mut self, queue: u64, fence: u64, value: u64) {
        self.be.signal(queue, fence, value);
        crate::lat::ev("signal", fence, self.be.submitted_serial());
        let v = self.fence_values.entry(fence).or_insert(0);
        *v = (*v).max(value);
        let serial = self.be.submitted_serial();
        if let Some(f) = self.on_signal.as_mut() {
            f(serial, fence, value);
        }
    }

    /// Whether a value wait is met: by memory, or by a bottom-of-pipe write submitted before it
    /// that the GPU has not completed yet (vkback runs one queue in submission order).
    pub(super) fn value_met(&self, w: &ValueWait, done: u64) -> bool {
        if w.address == 0 {
            return true;
        }
        if let Some(&(v, serial)) = self.label_writes.get(&w.address)
            && serial > done && w.holds_for(v)
        {
            return true;
        }
        let n = if w.wide { 8 } else { 4 };
        let mut raw = [0u8; 8];
        // A value nothing can read (not CPU-mapped and not in umem's mappings, `peek_small` reads both) is
        // an address the title gave that resolves to nothing: rule 32, loud (it was silently "met" until
        // boat30-3). It still counts as met, as victory-gpu does, so the queue goes on rather than hang.
        if !peek_small(w.address, &mut raw[..n]) {
            self.value_unreadable.set(self.value_unreadable.get() + 1);
            let a = w.address;
            umem::loud::fail("vkback live: a wait value cannot be read (counted as met)", || format!("address {a:#x}, {n} bytes"));
            return true;
        }
        w.holds_for(u64::from_le_bytes(raw))
    }

    /// Whether any of the lists has a value wait not met at its place (writes earlier in the
    /// submission count, as they run before it).
    pub(super) fn lists_wait(&self, lists: &[Option<Arc<Vec<Rec>>>]) -> bool {
        let done = self.be.completed_serial();
        let mut local: HashMap<u64, u64> = HashMap::new();
        for c in lists.iter().flatten().flat_map(|v| v.iter()) {
            // Only the wait and write calls matter; decoding the rest is skipped.
            if !matches!(Entry::from_u16(c.entry), Some(Entry::Write32 | Entry::Write64 | Entry::WaitValue | Entry::WaitValue64)) {
                continue;
            }
            let Ok(rec) = decode::decode_call(c.entry, c.this, &c.args) else { continue };
            match rec.call {
                Call::Write32 { address, value, .. } => {
                    local.insert(address, u64::from(value));
                }
                Call::Write64 { address, value, b: 0, .. } => {
                    local.insert(address, value);
                }
                Call::WaitValue { address, op, value } | Call::WaitValue64 { address, op, value } => {
                    let w = ValueWait { address, op, value, wide: matches!(rec.call, Call::WaitValue64 { .. }) };
                    if local.get(&address).is_some_and(|&v| w.holds_for(v)) {
                        continue;
                    }
                    if !self.value_met(&w, done) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// The held items as the present's dependency walk sees them.
    fn held_steps(&self) -> HashMap<u64, Vec<Step>> {
        let done = self.be.completed_serial();
        let fence_met = |f: u64, v: u64| self.fence_values.get(&f).copied().unwrap_or(0) >= v;
        self.held
            .iter()
            .map(|(&q, items)| {
                let steps = items
                    .iter()
                    .map(|h| match h {
                        Held::Part { src, cut, gate, .. } => Step {
                            values: gate.iter().filter(|w| !self.value_met(w, done)).copied().collect(),
                            writes: label_writes_of(cut.picks().map(|(i, _)| &src[i])),
                            ..Default::default()
                        },
                        &Held::Wait { fence, value, .. } => Step { fence: (!fence_met(fence, value)).then_some((fence, value)), ..Default::default() },
                        &Held::Signal { fence, value, .. } => Step { signal: Some((fence, value)), ..Default::default() },
                        Held::Remap { .. } => Step::default(),
                    })
                    .collect();
                (q, steps)
            })
            .collect()
    }

    /// The present on `queue`: runs what its frame depends on ([`present_needs`]), waiting for the remaps in
    /// there; what other queues hold stays held.
    pub(super) fn release_for_present(&mut self, queue: u64) {
        if self.held.values().all(|h| h.is_empty()) {
            return;
        }
        let (need, _) = present_needs(&self.held_steps(), queue);
        self.release(Some(need));
        if self.held.values().any(|h| !h.is_empty()) {
            self.held_stats.kept += 1;
        }
    }

    /// victory-gpu `queue::release_held`: runs what queues hold as far as their waits are met, each queue's
    /// in order, until nothing moves. `need` (a present, [`present_needs`]): per queue, how many front items
    /// must run now; a remap among them is waited for, and a wait among them that nothing held meets runs
    /// unmet once nothing else moves (counted). Any queue whose front wait stood `HELD_LIMIT` runs on (the
    /// safety net, counted and loud).
    fn release(&mut self, mut need: Option<HashMap<u64, usize>>) {
        if self.held.values().all(|h| h.is_empty()) {
            return;
        }
        // A needed queue whose front runs unmet (nothing else moved).
        let mut force: Option<u64> = None;
        loop {
            let mut moved = false;
            let mut queues: Vec<u64> = self.held.keys().copied().collect();
            queues.sort_unstable();
            for q in queues {
                loop {
                    let needed = need.as_ref().is_some_and(|n| n.get(&q).is_some_and(|&k| k > 0));
                    if matches!(self.held.get(&q).and_then(|h| h.front()), Some(Held::Remap { .. })) {
                        if !self.remap_front(q, needed) {
                            self.held_stats.since.entry(q).or_insert_with(Instant::now);
                            break;
                        }
                        self.popped(q, &mut need);
                        moved = true;
                        continue;
                    }
                    let done = self.be.completed_serial();
                    let met = match self.held.get(&q).and_then(|h| h.front()) {
                        None => {
                            if let Some(n) = need.as_mut() {
                                n.remove(&q);
                            }
                            break;
                        }
                        Some(Held::Part { gate, .. }) => gate.iter().all(|w| self.value_met(w, done)),
                        Some(Held::Wait { fence, value, .. }) => self.fence_values.get(fence).copied().unwrap_or(0) >= *value,
                        Some(Held::Signal { .. }) => true,
                        // Handled above.
                        Some(Held::Remap { .. }) => false,
                    };
                    if !met && !self.run_unmet(q, needed && force == Some(q)) {
                        break;
                    }
                    if force == Some(q) {
                        force = None;
                    }
                    self.popped(q, &mut need);
                    moved = true;
                    match self.held.get_mut(&q).and_then(|h| h.pop_front()) {
                        Some(Held::Part { list, src, cut, .. }) => {
                            self.run_list(list, &src, cut.picks());
                            self.stats.lists_run += 1;
                            self.be.submit(q, &[list]);
                            let serial = self.be.submitted_serial();
                            for (a, v) in label_writes_of(cut.picks().map(|(i, _)| &src[i])) {
                                self.label_writes.insert(a, (v, serial));
                            }
                        }
                        Some(Held::Signal { fence, value, .. }) => self.signal_now(q, fence, value),
                        Some(Held::Wait { .. }) | Some(Held::Remap { .. }) | None => {}
                    }
                }
            }
            if !moved {
                // Everything the present needs that could run ran; what is left of it stands at waits no
                // held item meets. The present goes on, so the oldest queue among them runs on unmet.
                let held = &self.held;
                force = need.as_ref().and_then(|n| n.iter().filter(|e| *e.1 > 0 && held.get(e.0).is_some_and(|h| !h.is_empty())).map(|e| *e.0).min());
                if force.is_none() {
                    break;
                }
            }
        }
        self.held.retain(|_, h| !h.is_empty());
        let held = &self.held;
        self.held_stats.since.retain(|q, _| held.contains_key(q));
    }

    /// The front of `q` waits for something not there yet: whether it runs anyway, because the present needs
    /// it and nothing held meets it (`dep`), or because it has stood `HELD_LIMIT` (both counted and loud).
    fn run_unmet(&mut self, q: u64, dep: bool) -> bool {
        let since = *self.held_stats.since.entry(q).or_insert_with(Instant::now);
        let (what, kind) = match self.held.get(&q).and_then(|h| h.front()) {
            Some(Held::Part { gate, .. }) => (format!("value waits {gate:x?}"), 1),
            Some(Held::Wait { fence, value, .. }) => (format!("fence {fence:#x} to {value} (at {})", self.fence_values.get(fence).copied().unwrap_or(0)), 0),
            _ => (String::new(), 0),
        };
        let stood = since.elapsed().as_secs_f64() * 1e3;
        let frame = self.stats.presents;
        if dep {
            // Not the console's behaviour (its present would wait for the value or signal); an error path.
            self.held_stats.dep_forced[kind] += 1;
            umem::loud::fail("vkback live: a wait the shown frame depends on was not met at a present, and nothing held meets it: its queue runs on", || format!("queue {q:#x}, {what}, stood {stood:.1} ms, at present {frame}"));
            return true;
        }
        if self.lag > 0 {
            // The renderer is behind the title (events queued behind this batch): what meets the wait may be
            // among them, so the stand counts only from when the renderer has caught up (presentwait b1: a 2.3 s
            // renderer stall made two waits "stand" past the limit, met by the events queued behind it).
            self.held_stats.since.insert(q, Instant::now());
            return false;
        }
        if since.elapsed() < HELD_LIMIT {
            return false;
        }
        self.held_stats.overdue += 1;
        umem::loud::fail("vkback live: a held wait stood at its queue's front past the limit: its queue runs on", || format!("queue {q:#x}, {what}, stood {stood:.1} ms (limit {} ms, our own), at present {frame}", HELD_LIMIT.as_millis()));
        true
    }

    /// The front of `q` ran (or was given up).
    fn popped(&mut self, q: u64, need: &mut Option<HashMap<u64, usize>>) {
        if let Some(k) = need.as_mut().and_then(|n| n.get_mut(&q)) {
            *k = k.saturating_sub(1);
        }
        if let Some(since) = self.held_stats.since.remove(&q) {
            self.held_stats.longest = self.held_stats.longest.max(since.elapsed());
        }
    }
}

pub(super) fn label_writes_of<'a>(calls: impl Iterator<Item = &'a Rec>) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = vec![];
    for c in calls {
        if !matches!(Entry::from_u16(c.entry), Some(Entry::Write32 | Entry::Write64)) {
            continue;
        }
        let Ok(rec) = decode::decode_call(c.entry, c.this, &c.args) else { continue };
        let w = match rec.call {
            Call::Write32 { address, value, .. } => (address, u64::from(value)),
            Call::Write64 { address, value, b: 0, .. } => (address, value),
            _ => continue,
        };
        out.retain(|x| x.0 != w.0);
        out.push(w);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait(fence: u64, value: u64) -> Step {
        Step { fence: Some((fence, value)), ..Default::default() }
    }
    fn signal(fence: u64, value: u64) -> Step {
        Step { signal: Some((fence, value)), ..Default::default() }
    }
    fn gate(address: u64, value: u64) -> Step {
        Step { values: vec![ValueWait { address, op: 7, value, wide: false }], ..Default::default() }
    }
    fn writes(address: u64, value: u64) -> Step {
        Step { writes: vec![(address, value)], ..Default::default() }
    }
    fn needs(steps: &[(u64, Vec<Step>)], queue: u64) -> (Vec<(u64, usize)>, u64) {
        let m: HashMap<u64, Vec<Step>> = steps.iter().cloned().collect();
        let (n, unmet) = present_needs(&m, queue);
        let mut v: Vec<(u64, usize)> = n.into_iter().filter(|e| e.1 > 0).collect();
        v.sort_unstable();
        (v, unmet)
    }

    #[test]
    fn other_queues_are_not_needed() {
        // Queue 2 holds a remap and work behind it; the present on queue 1 holds nothing.
        let s = vec![(1, vec![]), (2, vec![Step::default(), writes(0x100, 1)])];
        assert_eq!(needs(&s, 1), (vec![], 0));
        // The present's own queue: everything it holds.
        let s = vec![(1, vec![Step::default(), Step::default()]), (2, vec![Step::default()])];
        assert_eq!(needs(&s, 1), (vec![(1, 2)], 0));
    }

    #[test]
    fn a_fence_wait_needs_the_signal_and_what_is_before_it() {
        let s = vec![
            (1, vec![wait(9, 5), Step::default()]),
            (2, vec![Step::default(), signal(9, 5), Step::default()]),
            (3, vec![signal(9, 4)]),
        ];
        assert_eq!(needs(&s, 1), (vec![(1, 2), (2, 2)], 0));
    }

    #[test]
    fn needs_are_transitive() {
        // 1 waits on 2's signal, which stands behind 2's wait on 3's value write.
        let s = vec![
            (1, vec![wait(9, 1)]),
            (2, vec![gate(0x40, 3), signal(9, 1)]),
            (3, vec![Step::default(), writes(0x40, 3), Step::default()]),
            (4, vec![writes(0x40, 3)]),
        ];
        // Queue 4 writes the value too: any queue that can meet it is run up to there.
        assert_eq!(needs(&s, 1), (vec![(1, 1), (2, 2), (3, 2), (4, 1)], 0));
        // A write that does not meet the wait (2 < 3) is not a dependency.
        let s = vec![(1, vec![gate(0x40, 3)]), (2, vec![writes(0x40, 2)])];
        assert_eq!(needs(&s, 1), (vec![(1, 1)], 1));
    }

    #[test]
    fn waits_nothing_held_meets_are_counted() {
        let s = vec![(1, vec![wait(9, 1), gate(0x40, 1)]), (2, vec![signal(8, 1)])];
        assert_eq!(needs(&s, 1), (vec![(1, 2)], 2));
        // Met by an earlier item of its own queue: not counted.
        let s = vec![(1, vec![signal(9, 1), wait(9, 1)])];
        assert_eq!(needs(&s, 1), (vec![(1, 2)], 0));
    }
}
