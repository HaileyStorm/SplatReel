//! Indexed prefetch for a clip or part of one. Work is distributed across
//! workers with private scratch. Callbacks can fill renderer slots directly.
use super::{Decoder, REPEAT, RUNS};
use crate::{
    error::{check, Result},
    Entry, ZstdCodec,
};
use alloc::{sync::Arc, vec::Vec};
use core::{
    cmp::Reverse,
    ops::Range,
    sync::atomic::{AtomicUsize, Ordering},
};
use rayon::prelude::*;
use std::sync::OnceLock;

// Rayon may split a parallel iterator down to individual packets. Keep
// contexts alive across steals by giving each consumer one private state
// and a queue of independent jobs, largest first.
fn distribute<S, T: Sync>(
    jobs: &[T],
    init: impl Fn() -> Result<S> + Sync,
    run: impl Fn(&mut S, &T) -> Result<()> + Sync,
) -> Result<()> {
    let next = AtomicUsize::new(0);
    (0..jobs.len().min(rayon::current_num_threads()))
        .into_par_iter()
        .try_for_each(|_| {
            let mut state = init()?;
            while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                run(&mut state, job)?;
            }
            Ok(())
        })
}

pub(super) fn pack_parallel(
    toc: &mut [Entry],
    data: &mut Vec<u8>,
    pack: impl Fn(usize, Entry, &mut ZstdCodec) -> Result<(Entry, Vec<u8>)> + Sync,
) -> Result<()> {
    // Packets are never larger than their input. Bound queued results by
    // both bytes and count, even for a million tiny drawings.
    let mut first = 0;
    while first < toc.len() {
        let mut bytes = 0;
        let count = toc[first..]
            .iter()
            .take(4096)
            .take_while(|e| {
                bytes += e.raw as usize;
                bytes <= 128 * 1024 * 1024
            })
            .count();
        let entries = &mut toc[first..first + count];
        let mut order: Vec<_> = (0..count).collect();
        order.sort_unstable_by_key(|&i| Reverse(entries[i].raw));
        let slots: Vec<_> = (0..count).map(|_| OnceLock::new()).collect();
        distribute(&order, ZstdCodec::new, |z, &i| {
            let p = pack(first + i, entries[i], z)?;
            slots[i].set(p).expect("unique packet index");
            Ok(())
        })?;
        data.reserve(slots.iter().map(|p| p.get().unwrap().1.len()).sum());
        for (e, slot) in entries.iter_mut().zip(slots) {
            let (entry, packet) = slot.into_inner().unwrap();
            *e = entry;
            e.offset = data.len() as u64;
            data.extend_from_slice(&packet);
        }
        first += count;
    }
    Ok(())
}

fn spans(toc: &[Entry], request: Range<usize>) -> Result<Vec<Range<usize>>> {
    check(
        request.start <= request.end && request.end <= toc.len(),
        "Invalid prefetch range",
    )?;
    let mut jobs = Vec::new();
    if request.is_empty() {
        return Ok(jobs);
    }
    let chunk = request.len().div_ceil(rayon::current_num_threads());
    let mut first = request.start;
    for i in request.clone().skip(1) {
        if i - first >= chunk && toc[i].key as usize == i {
            jobs.push(first..i);
            first = i;
        }
    }
    jobs.push(first..request.end);
    Ok(jobs)
}

impl Decoder<'_> {
    /// Decode a range using the current Rayon pool. Calls can arrive out of
    /// order; bytes are borrowed for the callback only. After an error other
    /// jobs may already have filled some slots. Does not disturb the seek cache.
    pub fn visit_parallel(
        &self,
        request: Range<usize>,
        visit: impl Fn(usize, &[u8]) -> Result<()> + Sync,
    ) -> Result<()> {
        let rows = self
            .index()
            .get(request.clone())
            .ok_or(crate::Error::Invalid("Invalid prefetch range"))?;
        let total: u64 = rows.iter().map(|e| u64::from(e.raw)).sum();
        let target = total.div_ceil(rayon::current_num_threads() as u64);
        let mut jobs = Vec::new();
        let mut start = request.start;
        let mut weight = 0;
        for i in request.clone() {
            let e = &self.toc[i];
            // A copy/tint delta is much cheaper than decoding its surface
            // key twice. Share that key. Split long groups of heavier deltas
            // to distribute work even when there are only a few keys.
            let split = i - start >= 2 && weight >= target && !matches!(e.coding, REPEAT | RUNS);
            if i > start && (e.key != self.toc[start].key || split) {
                jobs.push((weight, start..i));
                start = i;
                weight = 0;
            }
            weight += u64::from(e.raw);
        }
        if start < request.end {
            jobs.push((weight, start..request.end));
        }
        jobs.sort_unstable_by_key(|job| Reverse(job.0));
        let (data, toc, prior, options) =
            (self.data.as_ref(), &self.toc, &self.prior, &self.options);
        distribute(
            &jobs,
            || {
                Ok(Decoder {
                    data: data.into(),
                    toc: Arc::clone(toc),
                    prior: Arc::clone(prior),
                    surface: Default::default(),
                    options: options.clone(),
                    z: ZstdCodec::new()?,
                    cached: None,
                    anchor: Vec::new(),
                    out: Vec::new(),
                })
            },
            |d, (_, span)| {
                for i in span.clone() {
                    visit(i, d.decode(i)?)?
                }
                Ok(())
            },
        )
    }
}

/// The same prefetch policy for existing WSP streams. Each job has its
/// own ordinary WSP reader and anchor cache.
pub fn visit_wsp_parallel(
    data: &[u8],
    request: Range<usize>,
    visit: impl Fn(usize, &[u8]) -> Result<()> + Sync,
) -> Result<()> {
    let jobs = spans(crate::Decoder::from_slice_zstd(data)?.index(), request)?;
    jobs.into_par_iter().try_for_each(|span| {
        let mut d = crate::Decoder::from_slice_zstd(data)?;
        for i in span {
            visit(i, d.decode(i)?)?
        }
        Ok(())
    })
}
