//! The renderer's side of title frees in stream order (freeorder.rs): the watermark it publishes, and
//! object releases (`GONE`) held back while a queue holds work submitted before them.
//!
//! A held list part replays its calls at their own event numbers (`ensure_obj` finds the object alive
//! at that number in the seq-versioned table), but the backend keys its objects by id: destroying an
//! image on its `GONE` while a held part still names it would make `ensure_obj` create it again with its
//! contents lost. So the backend side of a release waits until no queue holds anything numbered before it.
use super::{Held, Live};
use crate::freeorder::{self, Block, QueueFront};
use frame::backend::Backend;

/// Releases held back (`Live::gone_later`): (event number of the `GONE`, object id, its creation
/// number, when).
pub(super) type Later = Vec<(u64, u64, Option<u64>, std::time::Instant)>;

/// [released later, longest wait us, made again while held back (applied then, loud)].
#[derive(Default)]
pub(super) struct GoneStats(pub(super) [u64; 3]);

impl Live {
    /// The sequence number of the oldest item any queue holds (`u64::MAX`: none).
    fn oldest_held(&self) -> u64 {
        self.held.values().filter_map(|h| h.front()).map(held_seq).min().unwrap_or(u64::MAX)
    }

    /// The watermark (freeorder.rs `watermark`) from what queues hold now and the events handled.
    fn free_watermark(&self) -> u64 {
        let mut done = None;
        let mut blocks: Vec<(u64, Block, Vec<super::ValueWait>, &std::collections::VecDeque<Held>)> = vec![];
        for h in self.held.values() {
            let Some(front) = h.front() else { continue };
            let (block, gate) = match front {
                Held::Remap { .. } => (Block::Remap, vec![]),
                Held::Wait { fence, value, .. } => (Block::Fence(*fence, *value), vec![]),
                Held::Part { gate, .. } => {
                    let done = *done.get_or_insert_with(|| self.be.completed_serial());
                    let unmet: Vec<super::ValueWait> = gate.iter().filter(|w| !self.value_met(w, done)).copied().collect();
                    let mut addrs: Vec<u64> = unmet.iter().map(|w| w.address).collect();
                    addrs.dedup();
                    if addrs.is_empty() { (Block::Other, unmet) } else { (Block::Values(addrs), unmet) }
                }
                Held::Signal { .. } => (Block::Other, vec![]),
            };
            blocks.push((held_seq(front), block, gate, h));
        }
        if blocks.is_empty() {
            return self.next_seq;
        }
        // Label writes are decoded only when some front waits for a value.
        let any_values = blocks.iter().any(|b| matches!(b.1, Block::Values(_)));
        let mets: Vec<Box<dyn Fn(u64, u64) -> bool + '_>> = blocks
            .iter()
            .map(|b| {
                let gate = &b.2;
                Box::new(move |a: u64, v: u64| gate.iter().filter(|w| w.address == a).all(|w| w.holds_for(v))) as Box<dyn Fn(u64, u64) -> bool>
            })
            .collect();
        let fronts: Vec<QueueFront<'_>> = blocks
            .iter()
            .zip(&mets)
            .map(|((seq, block, _, h), met)| QueueFront {
                seq: *seq,
                block: block.clone(),
                signals: h.iter().filter_map(|x| if let Held::Signal { fence, value, .. } = x { Some((*fence, *value)) } else { None }).collect(),
                writes: if any_values {
                    h.iter()
                        .filter_map(|x| if let Held::Part { src, cut, .. } = x { Some(super::label_writes_of(cut.picks().map(|(i, _)| &src[i]))) } else { None })
                        .flatten()
                        .collect()
                } else {
                    vec![]
                },
                met: met.as_ref(),
            })
            .collect();
        freeorder::watermark(self.next_seq, &fronts)
    }

    /// A PE waiter whose position the watermark has not reached for `freeorder::LOUD_AFTER`: loud, once per
    /// position, with what holds the watermark (each held queue's front).
    fn report_long_wait(&mut self, w: u64) {
        let Some(p) = freeorder::long_waiter() else {
            self.long_wait = None;
            return;
        };
        let since = match self.long_wait {
            Some((q, at)) if q == p => at,
            Some((q, _)) if q == u64::MAX - p => return, // reported already
            _ => {
                self.long_wait = Some((p, std::time::Instant::now()));
                return;
            }
        };
        if since.elapsed() < freeorder::LOUD_AFTER {
            return;
        }
        self.long_wait = Some((u64::MAX - p, since));
        let fronts: Vec<String> = self
            .held
            .iter()
            .filter_map(|(q, h)| {
                let f = h.front()?;
                let what = match f {
                    Held::Remap { released, .. } => format!("remap released {:?} ago", released.map(|r| r.elapsed())),
                    Held::Wait { fence, value, .. } => format!("fence {fence:#x} to {value} (at {})", self.fence_values.get(fence).copied().unwrap_or(0)),
                    Held::Part { gate, .. } => format!("part, value waits {gate:x?}"),
                    Held::Signal { fence, value, .. } => format!("signal {fence:#x} {value}"),
                };
                Some(format!("queue {q:#x}: front {} {what}, {} held", held_seq(f), h.len()))
            })
            .collect();
        let (next, published) = (self.next_seq, self.published_w);
        umem::loud::fail("vkback live: a title thread waits for the free watermark for long", || {
            format!("position {p}, watermark now {w} (published {published}), next event {next}, held: [{}]", fronts.join("; "))
        });
    }

    /// After a batch or an idle tick: a grown watermark goes to the submission thread (published once
    /// every earlier submission reached the GPU queue), and releases no held work precedes any more
    /// are applied.
    pub(super) fn frees_tick(&mut self) {
        let w = self.free_watermark();
        if w > self.published_w {
            self.published_w = w;
            self.be.queue_call(Box::new(move || freeorder::publish(w)));
        }
        self.report_long_wait(w);
        if self.gone_later.is_empty() {
            return;
        }
        let oldest = self.oldest_held();
        let (due, wait): (Later, Later) = std::mem::take(&mut self.gone_later).into_iter().partition(|g| g.0 < oldest);
        self.gone_later = wait;
        for (_, id, created, at) in due {
            self.gone_stats.0[1] = self.gone_stats.0[1].max(at.elapsed().as_micros() as u64);
            self.release_object(id, created);
        }
    }

    /// An object's `GONE` at event `seq`: the backend side is released now, or once no queue holds work
    /// numbered before it (`frees_tick`).
    pub(super) fn gone(&mut self, seq: u64, id: u64) {
        self.known.remove(&id);
        let created = self.objects.get(id, seq).map(|o| o.created);
        if self.oldest_held() < seq {
            self.gone_stats.0[0] += 1;
            self.gone_later.push((seq, id, created, std::time::Instant::now()));
        } else {
            self.release_object(id, created);
        }
        self.objects.gone(seq, id);
    }

    /// A creation of `id`: a release of an earlier object with that id still held back goes first (the
    /// backend keys objects by id). Loud: held work before that release may still name the old object.
    pub(super) fn made_again(&mut self, id: u64) {
        let Some(i) = self.gone_later.iter().position(|g| g.1 == id) else { return };
        let (seq, _, created, _) = self.gone_later.remove(i);
        self.gone_stats.0[2] += 1;
        umem::loud::fail("vkback live: an object id is made again while held work before its release may name the old object", || {
            format!("id {id:#x}, released at event {seq}")
        });
        self.release_object(id, created);
    }

    /// The backend side of a release (`created`: the released object's creation number), as the `GONE`
    /// handling always did.
    fn release_object(&mut self, id: u64, created: Option<u64>) {
        self.be.warm_gone(id);
        self.be.sstore.gone(id);
        if created.is_some_and(|c| self.created.remove(&(id, c))) {
            self.be.destroy_object(id);
        }
        umem::lockwait::lock(&self.meta).unwrap().remove(&id);
    }

    /// The stats line's part.
    pub(super) fn frees_report(&self) -> String {
        let c = |i: usize| freeorder::COUNTS[i].load(std::sync::atomic::Ordering::Relaxed);
        format!(
            "frees in stream order: watermark {} (published {} times), PE waits for it {} ({:.1} ms, longest {:.1} ms); object releases held back behind held work {} (longest {:.1} ms, waiting now {}), made again while held back {}",
            self.published_w,
            c(0),
            c(1),
            c(2) as f64 / 1e3,
            c(3) as f64 / 1e3,
            self.gone_stats.0[0],
            self.gone_stats.0[1] as f64 / 1e3,
            self.gone_later.len(),
            self.gone_stats.0[2]
        )
    }
}

fn held_seq(h: &Held) -> u64 {
    match h {
        Held::Part { seq, .. } | Held::Signal { seq, .. } | Held::Wait { seq, .. } | Held::Remap { seq, .. } => *seq,
    }
}
