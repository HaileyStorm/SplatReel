use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::codec::{FrameDecoder, FrameEncoder};
use crate::compute::accelerate_packet;
use crate::decoder::Decoder;
use crate::error::{check, Result};
use crate::forest;
use crate::grid::{register_pose, Frame, Grid, Pose, Site};
use crate::lattice::{self, Field, Layout, Lookup, Search, Vec2, Votes, SIDE};
use crate::ordered::encode_ordered;
use crate::spatial::{encode_spatial, Candidate};
use crate::tracking::{guided, recode, Tracking};
use crate::tree::optimize_tree_packet;
use crate::wire::{
    build_directory, checksum, read_u32, validate_options, validate_timing, Drawing, Entry,
    FastStats, Options, Stats, StreamSource, TrackOptions, TrackPoint, TrackStats, TreeOptions,
    TreeStats, ENTRY_SIZE, HEADER_SIZE, MAX_DRAWINGS, MAX_RECORDS,
};

/// Output sink for writing WSP streams (works in `#![no_std]` via `Vec<u8>` or `std::io::Write + Seek`).
pub trait StreamSink {
    /// Verify the sink is initially empty and positioned at byte 0 before writing.
    fn prepare_empty(&mut self) -> Result<()>;
    fn write_all_bytes(&mut self, data: &[u8]) -> Result<()>;
    fn write_header_at_start(&mut self, header: &[u8], final_len: u64) -> Result<()>;
}

impl StreamSink for Vec<u8> {
    fn prepare_empty(&mut self) -> Result<()> {
        check(self.is_empty(), "Output stream must be initially empty")
    }

    fn write_all_bytes(&mut self, data: &[u8]) -> Result<()> {
        self.extend_from_slice(data);
        Ok(())
    }

    fn write_header_at_start(&mut self, header: &[u8], final_len: u64) -> Result<()> {
        check(
            self.len() >= header.len() && self.len() as u64 == final_len,
            "Directory write failed",
        )?;
        self[..header.len()].copy_from_slice(header);
        Ok(())
    }
}

#[cfg(feature = "std")]
pub struct WriteSeekSink<W: std::io::Write + std::io::Seek>(pub W);

#[cfg(feature = "std")]
impl<W: std::io::Write + std::io::Seek> StreamSink for WriteSeekSink<W> {
    fn prepare_empty(&mut self) -> Result<()> {
        use std::io::SeekFrom;
        let pos = self
            .0
            .stream_position()
            .map_err(|_| crate::Error::Invalid("Output stream must be seekable"))?;
        let end = self
            .0
            .seek(SeekFrom::End(0))
            .map_err(|_| crate::Error::Invalid("Output stream must be seekable"))?;
        check(pos == 0 && end == 0, "Output stream must be initially empty")
    }

    fn write_all_bytes(&mut self, data: &[u8]) -> Result<()> {
        self.0
            .write_all(data)
            .map_err(|_| crate::Error::Invalid("Packet write failed"))
    }

    fn write_header_at_start(&mut self, header: &[u8], final_len: u64) -> Result<()> {
        use std::io::SeekFrom;
        self.0
            .seek(SeekFrom::Start(0))
            .map_err(|_| crate::Error::Invalid("Directory write failed"))?;
        self.0
            .write_all(header)
            .map_err(|_| crate::Error::Invalid("Directory write failed"))?;
        let end = self
            .0
            .seek(SeekFrom::End(0))
            .map_err(|_| crate::Error::Invalid("Directory write failed"))?;
        check(end == final_len, "Directory write failed")?;
        self.0
            .flush()
            .map_err(|_| crate::Error::Invalid("Directory write failed"))?;
        Ok(())
    }
}

/// Encode `count` contiguous drawings into a WSP2 (default) or WSP3 (`--lattice`) stream.
pub fn encode_with<W, E, F>(
    out: &mut W,
    o: &Options,
    count: u32,
    mut source: F,
    z: &mut E,
) -> Result<Stats>
where
    W: StreamSink,
    E: FrameEncoder + FrameDecoder,
    F: FnMut(u32) -> Result<Drawing>,
{
    validate_options(o)?;
    check(
        count > 0 && count <= MAX_DRAWINGS,
        "Drawing count out of range",
    )?;
    let grid = Grid::new(o);
    let mut toc = vec![Entry::default(); count as usize];
    let header_len = (HEADER_SIZE + ENTRY_SIZE * count as usize) as u64;
    let mut stats = Stats {
        intra: header_len,
        encoded: header_len,
        ..Stats::default()
    };
    let blank = vec![0u8; header_len as usize];
    out.prepare_empty()?;
    out.write_all_bytes(&blank)?;

    let mut anchor = Pose::default();
    let mut key = 0u32;
    let mut planner = lattice::Planner::default();
    let max_level = z.max_level();

    let emit_packet = |out: &mut W,
                       toc: &mut [Entry],
                       stats: &mut Stats,
                       z: &mut E,
                       i: u32,
                       anchor_index: u32,
                       packet: &[u8]|
     -> Result<()> {
        let mut smaller = Vec::new();
        if o.tight {
            let raw_len = z.frame_content_size(packet)? as usize;
            let mut raw = vec![0u8; raw_len];
            z.decompress_exact(packet, &mut raw)?;
            for level in [19, 22] {
                if level == o.level || level > max_level {
                    continue;
                }
                let test = z.compress(&raw, level)?;
                let cur_len = if smaller.is_empty() {
                    packet.len()
                } else {
                    smaller.len()
                };
                if test.len() < cur_len {
                    smaller = test;
                }
            }
        }
        let best: &[u8] = if smaller.is_empty() {
            packet
        } else {
            &smaller
        };
        let e = &mut toc[i as usize];
        e.offset = stats.encoded;
        e.key = anchor_index;
        stats.keys += u32::from(i == anchor_index);
        e.raw = z.frame_content_size(best)? as u32;
        e.bytes = best.len() as u32;
        e.packet_crc = checksum(best);
        stats.encoded += u64::from(e.bytes);
        stats.records += u64::from(e.count);
        stats.uncompressed += u64::from(e.count) * u64::from(o.stride);
        out.write_all_bytes(best)
    };

    for i in 0..count {
        let a = source(i)?;
        validate_timing(&a.timing, if i > 0 { Some(&toc[i as usize - 1]) } else { None })?;
        let stride = o.stride as usize;
        check(
            !a.records.is_empty()
                && a.records.len() % stride == 0
                && (a.records.len() / stride) <= MAX_RECORDS as usize,
            "Record count out of range",
        )?;
        let e_count = (a.records.len() / stride) as u32;
        let e_crc = checksum(&a.records);
        toc[i as usize].timing = a.timing;
        toc[i as usize].count = e_count;
        toc[i as usize].crc = e_crc;

        let mut current = Pose::default();
        let mut patches = Vec::new();
        let is_spatial =
            o.stride == 16 && register_pose(&a.records, grid, &mut current.sites, &mut patches);
        current.spatial = is_spatial;
        toc[i as usize].spatial = is_spatial;

        let mut layout = Layout::new(grid, current.sites.len());
        let is_lattice = is_spatial && o.lattice && layout.prepare(&current.sites);
        toc[i as usize].lattice = is_lattice;
        if is_spatial {
            stats.spatial += 1;
        }

        let scheduled = o.plan && is_lattice;
        if !scheduled || a.cut || planner.full() {
            planner.flush(|idx, anc, pkt| {
                emit_packet(out, &mut toc, &mut stats, z, idx, anc, pkt)
            })?;
        }

        let trial = i > 0
            && !a.cut
            && (i - key) < o.group
            && anchor.spatial == is_spatial
            && toc[key as usize].lattice == is_lattice;

        let mut v = Candidate::default();
        if is_lattice {
            v.key = lattice::packet(&layout, &layout.raw, &[], &patches, z, o.level)?;
            if scheduled {
                stats.intra += v.key.len() as u64;
                planner.append(o, z, i, v.key, current.sites, &layout, &patches)?;
                key = i;
                continue;
            }
            if trial {
                v.delta = lattice::delta(o, &layout, &current.sites, &anchor.sites, &patches, z)?;
            }
        } else if is_spatial {
            let empty = Frame::new();
            let prev = if trial { &anchor.sites } else { &empty };
            v = encode_spatial(o.motion, grid, &current.sites, prev, &patches, z, o.level)?;
        } else {
            current.sites.clear();
            v.key = encode_ordered(&a.records, &[], stride, z, o.level)?;
            if trial {
                v.delta = encode_ordered(&a.records, &anchor.bytes, stride, z, o.level)?;
            }
        }

        let use_delta = trial && !v.delta.is_empty() && v.delta.len() + 16 < v.key.len();
        if !use_delta {
            key = i;
            if !is_spatial {
                current.bytes = a.records;
            }
            anchor = current;
        }
        let best = if use_delta { &v.delta } else { &v.key };
        stats.intra += v.key.len() as u64;
        emit_packet(out, &mut toc, &mut stats, z, i, key, best)?;
    }

    planner.flush(|idx, anc, pkt| emit_packet(out, &mut toc, &mut stats, z, idx, anc, pkt))?;
    let index = build_directory(o, &toc, false, false, false);
    out.write_header_at_start(&index, stats.encoded)?;
    Ok(stats)
}

/// Offline WSP3 -> WSP4 tracking & context-coding optimizer.
pub fn track_with<W, S, D, E, O>(
    out: &mut W,
    source: S,
    z_dec: D,
    z_enc: &mut E,
    opt: &TrackOptions,
    mut observe: Option<O>,
) -> Result<TrackStats>
where
    W: StreamSink,
    S: StreamSource,
    D: FrameDecoder,
    E: FrameEncoder,
    O: FnMut(u32, &[TrackPoint]),
{
    let mut d = Decoder::new(source, z_dec)?;
    check(
        d.version() == 3 && (1..=19).contains(&opt.level),
        "Tracking requires WSP3 and level 1..19",
    )?;
    let mut toc = d.index().to_vec();
    let mut cuts = opt.cuts.clone();
    cuts.sort_unstable();
    for &tick in &cuts {
        let i = d.find(tick)?;
        check(
            toc[i].timing.frame == tick && toc[i].key as usize == i,
            "Cut must start a key drawing",
        )?;
    }
    let options = d.options().clone();
    let grid = Grid::new(&options);
    let header_len = (HEADER_SIZE + ENTRY_SIZE * toc.len()) as u64;
    let mut stats = TrackStats {
        input: header_len,
        control: header_len,
        unlinked: header_len,
        pairwise: header_len,
        output: header_len,
        ..TrackStats::default()
    };
    let blank = vec![0u8; header_len as usize];
    out.prepare_empty()?;
    out.write_all_bytes(&blank)?;

    let mut tracking = Tracking::default();
    let mut previous = Frame::new();

    for i in 0..toc.len() {
        d.decode(i)?;
        let e = &mut toc[i];
        stats.input += u64::from(e.bytes);
        let mut best = d.packet.clone();
        let mut control = best.len() as u64;
        let mut unlinked = control;
        let mut pairwise = control;
        let key = e.key as usize == i;

        if !e.lattice {
            tracking.reset();
            previous.clear();
        } else {
            let f: Vec<Site> = if key {
                d.anchor.sites.clone()
            } else {
                d.working.sites.clone()
            };
            let raw = d.raw.as_slice();
            let split = read_u32(raw, 0) as usize;
            let mut at = 8usize;
            for _ in 0..5 {
                at += 4 + 4 * read_u32(raw, at) as usize;
            }
            let mut field = Field::new(grid, SIDE);
            if !key {
                let flen = field.data.len();
                field.data.copy_from_slice(&raw[at..at + flen]);
                at += flen;
            }
            let encoded = read_u32(raw, 4) as usize;
            let end = at
                + 10 * e.count as usize
                + if encoded != 0 {
                    encoded
                } else {
                    3 * e.count as usize
                };
            check(end <= raw.len(), "Bad patch offset")?;
            let patches = raw[end..].to_vec();

            let mut l = Layout::new(grid, f.len());
            check(l.prepare(&f) && l.split == split, "Inconsistent lattice")?;

            let discover = |past_frame: &[Site], past_lookup: &Lookup| -> Field {
                let mut search = Search::new(&f, past_frame, past_lookup, &l, SIDE);
                let mut votes = Votes::new(past_frame);
                for t in 0..search.field.count {
                    let v = if search.bins[t].len() >= 4 {
                        search.motion(t, &mut votes)
                    } else {
                        Vec2::default()
                    };
                    search.field.put_vector(t, v, 0);
                }
                search.field
            };

            let mut coarse = Field::new(grid, SIDE);
            if previous.is_empty() || cuts.binary_search(&e.timing.frame).is_ok() {
                tracking.first(&f, i as u32);
                stats.longest = stats.longest.max(1);
            } else {
                let mut past = Lookup::new(grid, &previous);
                for j in 0..previous.len() {
                    past.add(&previous, j);
                }
                coarse = discover(&previous, &past);
                let prior = if !key && e.key as usize == i - 1 {
                    &field
                } else {
                    &coarse
                };
                let elapsed = toc[i - 1].timing.hold;
                let prior_ticks = if i > 1 { toc[i - 2].timing.hold } else { 1 };
                tracking.advance(
                    &f,
                    i as u32,
                    &previous,
                    &past,
                    prior,
                    &coarse,
                    &mut stats,
                    elapsed,
                    prior_ticks,
                );
            }
            let e = &mut toc[i];
            if key {
                tracking.mark_key();
            }
            if let Some(ref mut obs) = observe {
                let observation: Vec<TrackPoint> = tracking
                    .tracks
                    .iter()
                    .enumerate()
                    .map(|(j, t)| TrackPoint {
                        id: t.id,
                        age: t.life,
                        x: f[j].p.x,
                        y: f[j].p.y,
                    })
                    .collect();
                obs(e.timing.frame, &observation);
            }

            let anchor_sites = &d.anchor.sites;
            let anchor_lookup = d.reference.as_deref();
            let mut try_field = |test: &Field,
                                 cand_coding: u32,
                                 best: &mut Vec<u8>,
                                 coding: &mut u32|
             -> Result<()> {
                let data = if !key {
                    lattice::residuals(&f, &l, anchor_sites, anchor_lookup.unwrap(), test)
                } else {
                    Vec::new()
                };
                let res_slice = if key { &l.raw } else { &data };
                let field_slice: &[u8] = if key { &[] } else { &test.data };
                let packet = recode(&l, res_slice, field_slice, &patches, z_enc, opt)?;
                if packet.len() < best.len() {
                    *best = packet;
                    *coding = cand_coding;
                }
                Ok(())
            };

            try_field(&field, 1, &mut best, &mut e.coding)?;
            control = best.len() as u64;
            unlinked = control;
            pairwise = control;

            if !key {
                let ref_lookup = anchor_lookup.unwrap();
                let mut pair = Tracking::default();
                pair.first(anchor_sites, e.key);
                pair.mark_key();
                let mut ignored = TrackStats::default();
                if e.key as usize != i - 1 {
                    coarse = discover(anchor_sites, ref_lookup);
                }
                pair.advance(
                    &f,
                    i as u32,
                    anchor_sites,
                    ref_lookup,
                    &field,
                    &coarse,
                    &mut ignored,
                    1,
                    1,
                );
                let mut fallback: [Vec<u8>; 2] = Default::default();
                let mut single: [Vec<u8>; 2] = Default::default();
                for stage in 0..3usize {
                    let src_track = match stage {
                        0 => None,
                        1 => Some(&pair),
                        _ => Some(&tracking),
                    };
                    for j in 0..2usize {
                        let span = if j != 0 { 16 } else { 32 };
                        let test =
                            guided(src_track, &l, &f, anchor_sites, ref_lookup, &field, span)?;
                        if test.data != field.data
                            && test.data != fallback[j]
                            && test.data != single[j]
                        {
                            try_field(&test, if j != 0 { 3 } else { 1 }, &mut best, &mut e.coding)?;
                        }
                        if stage == 0 {
                            fallback[j] = test.data;
                        } else if stage == 1 {
                            single[j] = test.data;
                        }
                    }
                    if stage == 0 {
                        unlinked = best.len() as u64;
                    } else if stage == 1 {
                        pairwise = best.len() as u64;
                    }
                }
                if (best.len() as u64) < pairwise {
                    stats.uses += 1;
                }
            }
            stats.fine += u32::from(e.coding == 3);
            stats.compact += u32::from(e.coding > 0);
            previous = f;
        }

        let e = &mut toc[i];
        stats.control += control;
        stats.unlinked += unlinked;
        stats.pairwise += pairwise;
        e.offset = stats.output;
        e.bytes = best.len() as u32;
        e.raw = d.zstd.frame_content_size(&best)? as u32;
        e.packet_crc = checksum(&best);
        stats.output += u64::from(e.bytes);
        out.write_all_bytes(&best)?;
    }

    let index = build_directory(&options, &toc, true, false, false);
    out.write_header_at_start(&index, stats.output)?;
    Ok(stats)
}

/// Offline WSP4 -> WSP5 footprint quadtree optimizer.
pub fn tree_with<W, S, D, E>(
    out: &mut W,
    source: S,
    z_dec: D,
    z_enc: &mut E,
    opt: &TreeOptions,
) -> Result<TreeStats>
where
    W: StreamSink,
    S: StreamSource,
    D: FrameDecoder,
    E: FrameEncoder,
{
    let mut d = Decoder::new(source, z_dec)?;
    check(
        d.version() == 4 && (1..=19).contains(&opt.level),
        "Tree optimization requires WSP4 and level 1..19",
    )?;
    let mut toc = d.index().to_vec();
    let options = d.options().clone();
    let grid = Grid::new(&options);
    let header_len = (HEADER_SIZE + ENTRY_SIZE * toc.len()) as u64;
    let mut stats = TreeStats {
        input: header_len,
        spatial: header_len,
        temporal: header_len,
        output: header_len,
        ..TreeStats::default()
    };
    let blank = vec![0u8; header_len as usize];
    out.prepare_empty()?;
    out.write_all_bytes(&blank)?;

    let mut anchor: Option<Box<forest::Map>> = None;

    for (i, e) in toc.iter_mut().enumerate() {
        d.decode(i)?;
        let key = e.key as usize == i;
        if key {
            anchor = None;
        }
        let original = e.coding;
        let mut spatial_len = d.packet.len() as u64;
        let mut temporal_len = d.packet.len() as u64;
        let best = if e.lattice {
            let f = if key {
                &d.anchor.sites
            } else {
                &d.working.sites
            };
            let split = read_u32(&d.raw, 0) as usize;
            if key {
                let mut m = Box::new(forest::Map::new(grid, Vec::new()));
                if m.build(f, split) {
                    m.mark(f, split);
                    anchor = Some(m);
                }
            }
            let res = optimize_tree_packet(
                grid,
                key,
                original,
                e.count as usize,
                &d.raw,
                &d.packet,
                f,
                anchor.as_deref(),
                opt,
                z_enc,
            )?;
            e.coding = res.coding;
            spatial_len = res.spatial;
            temporal_len = res.temporal;
            stats.tested += res.tested;
            stats.splits += res.splits;
            stats.merges += res.merges;
            stats.duplicates += res.duplicates;
            res.best
        } else {
            d.packet.clone()
        };

        stats.input += u64::from(e.bytes);
        stats.spatial += spatial_len;
        stats.temporal += temporal_len;
        stats.trees += u32::from((e.coding & 4) != 0);
        stats.referenced += u32::from((e.coding & 8) != 0);
        stats.detail += u32::from((e.coding & 16) != 0);
        e.offset = stats.output;
        e.bytes = best.len() as u32;
        e.raw = d.zstd.frame_content_size(&best)? as u32;
        e.packet_crc = checksum(&best);
        stats.output += u64::from(e.bytes);
        out.write_all_bytes(&best)?;
    }

    let index = build_directory(&options, &toc, true, true, false);
    out.write_header_at_start(&index, stats.output)?;
    Ok(stats)
}

/// Offline WSP5 -> WSP6 interleaved-tree + refined-table repacker.
pub fn accelerate_with<W, S, D, E>(
    out: &mut W,
    source: S,
    z_dec: D,
    z_enc: &mut E,
    opt: &TreeOptions,
) -> Result<FastStats>
where
    W: StreamSink,
    S: StreamSource,
    D: FrameDecoder,
    E: FrameEncoder,
{
    let mut d = Decoder::new(source, z_dec)?;
    check(
        d.version() == 5 && (1..=19).contains(&opt.level),
        "Accelerate requires WSP5 and level 1..19",
    )?;
    let mut toc = d.index().to_vec();
    let options = d.options().clone();
    let grid = Grid::new(&options);
    let header_len = (HEADER_SIZE + ENTRY_SIZE * toc.len()) as u64;
    let mut stats = FastStats {
        input: header_len,
        output: header_len,
        ..FastStats::default()
    };
    let blank = vec![0u8; header_len as usize];
    out.prepare_empty()?;
    out.write_all_bytes(&blank)?;

    let mut prior: Option<Box<forest::Map>> = None;

    for (i, e) in toc.iter_mut().enumerate() {
        d.decode(i)?;
        let key = e.key as usize == i;
        let f = if key {
            &d.anchor.sites
        } else {
            &d.working.sites
        };
        if key {
            prior = None;
            if e.lattice {
                let mut m = Box::new(forest::Map::new(grid, Vec::new()));
                let bound = read_u32(&d.raw, 0) as usize;
                if m.build(f, bound) {
                    m.mark(f, bound);
                    prior = Some(m);
                }
            }
        }

        if (e.coding & 4) != 0 {
            stats.tested += 1;
        }
        let (best, coding, accel) = accelerate_packet(
            grid,
            key,
            e.coding,
            e.count as usize,
            &d.raw,
            &d.packet,
            f,
            prior.as_deref(),
            opt,
            z_enc,
        )?;
        if accel {
            e.coding = coding;
            stats.accelerated += 1;
        }

        stats.input += u64::from(e.bytes);
        e.offset = stats.output;
        e.bytes = best.len() as u32;
        e.raw = d.zstd.frame_content_size(&best)? as u32;
        e.packet_crc = checksum(&best);
        stats.output += u64::from(e.bytes);
        out.write_all_bytes(&best)?;
    }

    let index = build_directory(&options, &toc, true, true, true);
    out.write_header_at_start(&index, stats.output)?;
    Ok(stats)
}

/// Rayon-parallelized offline encoders producing 100% bit-exact identical streams to single-threaded mode.
#[cfg(all(feature = "rayon", feature = "zstd"))]
pub mod parallel {
    use super::*;
    use crate::codec::ZstdCodec;
    use rayon::prelude::*;

    /// Parallel WSP2/WSP3 encode: precomputes per-frame registration, intra layout, and key packets
    /// across all CPU cores, then assembles keyframe groups deterministically.
    pub fn encode_parallel<W, F>(
        out: &mut W,
        o: &Options,
        count: u32,
        mut source: F,
    ) -> Result<Stats>
    where
        W: StreamSink,
        F: FnMut(u32) -> Result<Drawing>,
    {
        validate_options(o)?;
        check(
            count > 0 && count <= MAX_DRAWINGS,
            "Drawing count out of range",
        )?;
        let grid = Grid::new(o);
        let stride = o.stride as usize;

        // Load drawings in order and validate timeline sequentially.
        let mut drawings = Vec::with_capacity(count as usize);
        let mut toc = vec![Entry::default(); count as usize];
        for i in 0..count {
            let a = source(i)?;
            validate_timing(&a.timing, if i > 0 { Some(&toc[i as usize - 1]) } else { None })?;
            check(
                !a.records.is_empty()
                    && a.records.len() % stride == 0
                    && (a.records.len() / stride) <= MAX_RECORDS as usize,
                "Record count out of range",
            )?;
            toc[i as usize].timing = a.timing;
            toc[i as usize].count = (a.records.len() / stride) as u32;
            drawings.push(a);
        }

        // Parallel per-frame preparation: CRC, register_pose, Layout::prepare, intra key packet.
        struct Prepared {
            crc: u32,
            cut: bool,
            records: Vec<u8>,
            sites: Frame,
            patches: Vec<u8>,
            spatial: bool,
            lattice: bool,
            layout: Option<Layout>,
            key_packet: Vec<u8>,
        }

        let prepared: Vec<Prepared> = drawings
            .into_par_iter()
            .map(|a| -> Result<Prepared> {
                let mut z = ZstdCodec::new()?;
                let crc = checksum(&a.records);
                let mut sites = Frame::new();
                let mut patches = Vec::new();
                let is_spatial =
                    o.stride == 16 && register_pose(&a.records, grid, &mut sites, &mut patches);
                let mut layout_opt = None;
                let mut is_lattice = false;
                if is_spatial && o.lattice {
                    let mut l = Layout::new(grid, sites.len());
                    if l.prepare(&sites) {
                        is_lattice = true;
                        layout_opt = Some(l);
                    }
                }
                let key_packet = if let Some(ref l) = layout_opt {
                    lattice::packet(l, &l.raw, &[], &patches, &mut z, o.level)?
                } else if is_spatial {
                    let empty = Frame::new();
                    encode_spatial(o.motion, grid, &sites, &empty, &patches, &mut z, o.level)?.key
                } else {
                    sites.clear();
                    encode_ordered(&a.records, &[], stride, &mut z, o.level)?
                };
                Ok(Prepared {
                    crc,
                    cut: a.cut,
                    records: if is_spatial { Vec::new() } else { a.records },
                    sites,
                    patches,
                    spatial: is_spatial,
                    lattice: is_lattice,
                    layout: layout_opt,
                    key_packet,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let header_len = (HEADER_SIZE + ENTRY_SIZE * count as usize) as u64;
        let mut stats = Stats {
            intra: header_len,
            encoded: header_len,
            ..Stats::default()
        };
        let blank = vec![0u8; header_len as usize];
        out.prepare_empty()?;
        out.write_all_bytes(&blank)?;

        let mut z = ZstdCodec::new()?;
        let max_level = z.max_level();
        let mut planner = lattice::Planner::default();
        let mut anchor_idx: Option<usize> = None;
        let mut key = 0u32;

        let emit_packet = |out: &mut W,
                           toc: &mut [Entry],
                           stats: &mut Stats,
                           z: &mut ZstdCodec,
                           i: u32,
                           anchor_index: u32,
                           packet: &[u8]|
         -> Result<()> {
            let mut smaller = Vec::new();
            if o.tight {
                let raw_len = z.frame_content_size(packet)? as usize;
                let mut raw = vec![0u8; raw_len];
                z.decompress_exact(packet, &mut raw)?;
                for level in [19, 22] {
                    if level == o.level || level > max_level {
                        continue;
                    }
                    let test = z.compress(&raw, level)?;
                    let cur_len = if smaller.is_empty() {
                        packet.len()
                    } else {
                        smaller.len()
                    };
                    if test.len() < cur_len {
                        smaller = test;
                    }
                }
            }
            let best: &[u8] = if smaller.is_empty() { packet } else { &smaller };
            let e = &mut toc[i as usize];
            e.offset = stats.encoded;
            e.key = anchor_index;
            stats.keys += u32::from(i == anchor_index);
            e.raw = z.frame_content_size(best)? as u32;
            e.bytes = best.len() as u32;
            e.packet_crc = checksum(best);
            stats.encoded += u64::from(e.bytes);
            stats.records += u64::from(e.count);
            stats.uncompressed += u64::from(e.count) * u64::from(o.stride);
            out.write_all_bytes(best)
        };

        // For non-planned lattice/spatial/ordered groups, if the group schedule is fixed
        // (i.e. all frames in [key+1 .. min(count, key+group)) share spatial/lattice and no cut),
        // we can compute all delta candidates against anchor `key` in parallel!
        let mut i = 0usize;
        while i < count as usize {
            let p = &prepared[i];
            toc[i].crc = p.crc;
            toc[i].spatial = p.spatial;
            toc[i].lattice = p.lattice;
            if p.spatial {
                stats.spatial += 1;
            }
            let scheduled = o.plan && p.lattice;
            if !scheduled || p.cut || planner.full() {
                planner.flush(|idx, anc, pkt| {
                    emit_packet(out, &mut toc, &mut stats, &mut z, idx, anc, pkt)
                })?;
            }
            if scheduled {
                stats.intra += p.key_packet.len() as u64;
                planner.append(
                    o,
                    &mut z,
                    i as u32,
                    p.key_packet.clone(),
                    p.sites.clone(),
                    p.layout.as_ref().unwrap(),
                    &p.patches,
                )?;
                key = i as u32;
                anchor_idx = Some(i);
                i += 1;
                continue;
            }

            let trial = i > 0
                && !p.cut
                && (i as u32 - key) < o.group
                && anchor_idx.is_some_and(|a| {
                    prepared[a].spatial == p.spatial && prepared[a].lattice == p.lattice
                });

            if !trial {
                key = i as u32;
                anchor_idx = Some(i);
                stats.intra += p.key_packet.len() as u64;
                emit_packet(out, &mut toc, &mut stats, &mut z, i as u32, key, &p.key_packet)?;
                // Speculatively compute deltas for the next up to `group - 1` eligible drawings in parallel!
                let mut batch_end = i + 1;
                while batch_end < count as usize
                    && (batch_end - i) < o.group as usize
                    && !prepared[batch_end].cut
                    && prepared[batch_end].spatial == p.spatial
                    && prepared[batch_end].lattice == p.lattice
                {
                    batch_end += 1;
                }
                if batch_end > i + 1 {
                    let anc = &prepared[i];
                    let deltas: Vec<Vec<u8>> = ((i + 1)..batch_end)
                        .into_par_iter()
                        .map(|j| -> Result<Vec<u8>> {
                            let mut z_loc = ZstdCodec::new()?;
                            let pj = &prepared[j];
                            if pj.lattice {
                                lattice::delta(
                                    o,
                                    pj.layout.as_ref().unwrap(),
                                    &pj.sites,
                                    &anc.sites,
                                    &pj.patches,
                                    &mut z_loc,
                                )
                            } else if pj.spatial {
                                Ok(encode_spatial(
                                    o.motion,
                                    grid,
                                    &pj.sites,
                                    &anc.sites,
                                    &pj.patches,
                                    &mut z_loc,
                                    o.level,
                                )?
                                .delta)
                            } else {
                                encode_ordered(
                                    &pj.records,
                                    &anc.records,
                                    stride,
                                    &mut z_loc,
                                    o.level,
                                )
                            }
                        })
                        .collect::<Result<Vec<_>>>()?;

                    let mut next_i = batch_end;
                    for (offset, delta_pkt) in deltas.into_iter().enumerate() {
                        let j = i + 1 + offset;
                        let pj = &prepared[j];
                        let use_delta =
                            !delta_pkt.is_empty() && delta_pkt.len() + 16 < pj.key_packet.len();
                        if !use_delta {
                            // Keyframe switched early! Re-run loop starting at j as new anchor.
                            next_i = j;
                            break;
                        }
                        toc[j].crc = pj.crc;
                        toc[j].spatial = pj.spatial;
                        toc[j].lattice = pj.lattice;
                        if pj.spatial {
                            stats.spatial += 1;
                        }
                        stats.intra += pj.key_packet.len() as u64;
                        emit_packet(out, &mut toc, &mut stats, &mut z, j as u32, key, &delta_pkt)?;
                    }
                    i = next_i;
                } else {
                    i += 1;
                }
            } else {
                // Fallback single frame (only reached after early keyframe break).
                let anc = &prepared[anchor_idx.unwrap()];
                let delta_pkt = if p.lattice {
                    lattice::delta(
                        o,
                        p.layout.as_ref().unwrap(),
                        &p.sites,
                        &anc.sites,
                        &p.patches,
                        &mut z,
                    )?
                } else if p.spatial {
                    encode_spatial(
                        o.motion,
                        grid,
                        &p.sites,
                        &anc.sites,
                        &p.patches,
                        &mut z,
                        o.level,
                    )?
                    .delta
                } else {
                    encode_ordered(&p.records, &anc.records, stride, &mut z, o.level)?
                };
                let use_delta = !delta_pkt.is_empty() && delta_pkt.len() + 16 < p.key_packet.len();
                if !use_delta {
                    key = i as u32;
                    anchor_idx = Some(i);
                }
                let best = if use_delta { &delta_pkt } else { &p.key_packet };
                stats.intra += p.key_packet.len() as u64;
                emit_packet(out, &mut toc, &mut stats, &mut z, i as u32, key, best)?;
                i += 1;
            }
        }

        planner.flush(|idx, anc, pkt| emit_packet(out, &mut toc, &mut stats, &mut z, idx, anc, pkt))?;
        let index = build_directory(o, &toc, false, false, false);
        out.write_header_at_start(&index, stats.encoded)?;
        Ok(stats)
    }

    /// Parallel WSP3 -> WSP4 tracking optimizer: runs lightweight sequential trajectory linking,
    /// then parallelizes all per-frame `guided` + `recode` Zstd trials across CPU cores.
    pub fn track_parallel<W, S, D, O>(
        out: &mut W,
        source: S,
        z_dec: D,
        opt: &TrackOptions,
        mut observe: Option<O>,
    ) -> Result<TrackStats>
    where
        W: StreamSink,
        S: StreamSource,
        D: FrameDecoder,
        O: FnMut(u32, &[TrackPoint]),
    {
        let mut d = Decoder::new(source, z_dec)?;
        check(
            d.version() == 3 && (1..=19).contains(&opt.level),
            "Tracking requires WSP3 and level 1..19",
        )?;
        let mut toc = d.index().to_vec();
        let mut cuts = opt.cuts.clone();
        cuts.sort_unstable();
        for &tick in &cuts {
            let i = d.find(tick)?;
            check(
                toc[i].timing.frame == tick && toc[i].key as usize == i,
                "Cut must start a key drawing",
            )?;
        }
        let options = d.options().clone();
        let grid = Grid::new(&options);
        let header_len = (HEADER_SIZE + ENTRY_SIZE * toc.len()) as u64;
        let mut stats = TrackStats {
            input: header_len,
            control: header_len,
            unlinked: header_len,
            pairwise: header_len,
            output: header_len,
            ..TrackStats::default()
        };

        struct FrameJob {
            index: usize,
            key: bool,
            key_idx: u32,
            lattice: bool,
            orig_packet: Vec<u8>,
            f: Frame,
            anchor_sites: Frame,
            field: Field,
            coarse: Field,
            patches: Vec<u8>,
            layout: Option<Layout>,
            tracking_snapshot: Tracking,
        }

        let mut tracking = Tracking::default();
        let mut previous = Frame::new();
        let mut jobs = Vec::with_capacity(toc.len());

        // Phase 1: Decode WSP3 + sequential trajectory linking (very fast, ~0.1s).
        for i in 0..toc.len() {
            d.decode(i)?;
            let e = toc[i];
            stats.input += u64::from(e.bytes);
            let key = e.key as usize == i;
            if !e.lattice {
                tracking.reset();
                previous.clear();
                jobs.push(FrameJob {
                    index: i,
                    key,
                    key_idx: e.key,
                    lattice: false,
                    orig_packet: d.packet.clone(),
                    f: Frame::new(),
                    anchor_sites: Frame::new(),
                    field: Field::new(grid, SIDE),
                    coarse: Field::new(grid, SIDE),
                    patches: Vec::new(),
                    layout: None,
                    tracking_snapshot: Tracking::default(),
                });
                continue;
            }

            let f = if key {
                d.anchor.sites.clone()
            } else {
                d.working.sites.clone()
            };
            let raw = d.raw.as_slice();
            let split = read_u32(raw, 0) as usize;
            let mut at = 8usize;
            for _ in 0..5 {
                at += 4 + 4 * read_u32(raw, at) as usize;
            }
            let mut field = Field::new(grid, SIDE);
            if !key {
                let flen = field.data.len();
                field.data.copy_from_slice(&raw[at..at + flen]);
                at += flen;
            }
            let encoded = read_u32(raw, 4) as usize;
            let end = at
                + 10 * e.count as usize
                + if encoded != 0 {
                    encoded
                } else {
                    3 * e.count as usize
                };
            check(end <= raw.len(), "Bad patch offset")?;
            let patches = raw[end..].to_vec();

            let mut l = Layout::new(grid, f.len());
            check(l.prepare(&f) && l.split == split, "Inconsistent lattice")?;

            let mut coarse = Field::new(grid, SIDE);
            if previous.is_empty() || cuts.binary_search(&e.timing.frame).is_ok() {
                tracking.first(&f, i as u32);
                stats.longest = stats.longest.max(1);
            } else {
                let mut past = Lookup::new(grid, &previous);
                for j in 0..previous.len() {
                    past.add(&previous, j);
                }
                let mut search = Search::new(&f, &previous, &past, &l, SIDE);
                let mut votes = Votes::new(&previous);
                for t in 0..search.field.count {
                    let v = if search.bins[t].len() >= 4 {
                        search.motion(t, &mut votes)
                    } else {
                        Vec2::default()
                    };
                    search.field.put_vector(t, v, 0);
                }
                coarse = search.field;
                let prior = if !key && e.key as usize == i - 1 {
                    &field
                } else {
                    &coarse
                };
                let elapsed = toc[i - 1].timing.hold;
                let prior_ticks = if i > 1 { toc[i - 2].timing.hold } else { 1 };
                tracking.advance(
                    &f,
                    i as u32,
                    &previous,
                    &past,
                    prior,
                    &coarse,
                    &mut stats,
                    elapsed,
                    prior_ticks,
                );
            }
            if key {
                tracking.mark_key();
            }
            if let Some(ref mut obs) = observe {
                let observation: Vec<TrackPoint> = tracking
                    .tracks
                    .iter()
                    .enumerate()
                    .map(|(j, t)| TrackPoint {
                        id: t.id,
                        age: t.life,
                        x: f[j].p.x,
                        y: f[j].p.y,
                    })
                    .collect();
                obs(e.timing.frame, &observation);
            }

            let anchor_sites = if key {
                Frame::new()
            } else {
                d.anchor.sites.clone()
            };
            let snap = if key {
                Tracking::default()
            } else {
                tracking.clone()
            };
            previous = f.clone();

            jobs.push(FrameJob {
                index: i,
                key,
                key_idx: e.key,
                lattice: true,
                orig_packet: d.packet.clone(),
                f,
                anchor_sites,
                field,
                coarse,
                patches,
                layout: Some(l),
                tracking_snapshot: snap,
            });
        }

        // Phase 2: Parallel per-frame guided field trials & Zstd recode.
        struct FrameOut {
            best: Vec<u8>,
            coding: u32,
            control: u64,
            unlinked: u64,
            pairwise: u64,
            uses: u32,
            fine: u32,
            compact: u32,
            raw_len: u32,
        }

        let results: Vec<FrameOut> = jobs
            .into_par_iter()
            .map(|job| -> Result<FrameOut> {
                let mut z = ZstdCodec::new()?;
                let mut best = job.orig_packet;
                let mut coding = 0u32;
                let mut control = best.len() as u64;
                let mut unlinked = control;
                let mut pairwise = control;
                let mut uses = 0u32;

                if job.lattice {
                    let l = job.layout.as_ref().unwrap();
                    let ref_lookup = if job.key {
                        None
                    } else {
                        let mut lu = Lookup::new(grid, &job.anchor_sites);
                        for j in 0..job.anchor_sites.len() {
                            lu.add(&job.anchor_sites, j);
                        }
                        Some(lu)
                    };

                    let mut try_field = |test: &Field,
                                         cand_coding: u32,
                                         best: &mut Vec<u8>,
                                         coding: &mut u32|
                     -> Result<()> {
                        let data = if !job.key {
                            lattice::residuals(
                                &job.f,
                                l,
                                &job.anchor_sites,
                                ref_lookup.as_ref().unwrap(),
                                test,
                            )
                        } else {
                            Vec::new()
                        };
                        let res_slice = if job.key { &l.raw } else { &data };
                        let field_slice: &[u8] = if job.key { &[] } else { &test.data };
                        let packet = recode(l, res_slice, field_slice, &job.patches, &mut z, opt)?;
                        if packet.len() < best.len() {
                            *best = packet;
                            *coding = cand_coding;
                        }
                        Ok(())
                    };

                    try_field(&job.field, 1, &mut best, &mut coding)?;
                    control = best.len() as u64;
                    unlinked = control;
                    pairwise = control;

                    if !job.key {
                        let rl = ref_lookup.as_ref().unwrap();
                        let mut pair = Tracking::default();
                        pair.first(&job.anchor_sites, job.key_idx);
                        pair.mark_key();
                        let mut ignored = TrackStats::default();
                        let coarse = if job.key_idx as usize != job.index - 1 {
                            let mut search = Search::new(&job.f, &job.anchor_sites, rl, l, SIDE);
                            let mut votes = Votes::new(&job.anchor_sites);
                            for t in 0..search.field.count {
                                let v = if search.bins[t].len() >= 4 {
                                    search.motion(t, &mut votes)
                                } else {
                                    Vec2::default()
                                };
                                search.field.put_vector(t, v, 0);
                            }
                            search.field
                        } else {
                            job.coarse
                        };
                        pair.advance(
                            &job.f,
                            job.index as u32,
                            &job.anchor_sites,
                            rl,
                            &job.field,
                            &coarse,
                            &mut ignored,
                            1,
                            1,
                        );
                        let mut fallback: [Vec<u8>; 2] = Default::default();
                        let mut single: [Vec<u8>; 2] = Default::default();
                        for stage in 0..3usize {
                            let src_track = match stage {
                                0 => None,
                                1 => Some(&pair),
                                _ => Some(&job.tracking_snapshot),
                            };
                            for j in 0..2usize {
                                let span = if j != 0 { 16 } else { 32 };
                                let test = guided(
                                    src_track,
                                    l,
                                    &job.f,
                                    &job.anchor_sites,
                                    rl,
                                    &job.field,
                                    span,
                                )?;
                                if test.data != job.field.data
                                    && test.data != fallback[j]
                                    && test.data != single[j]
                                {
                                    try_field(
                                        &test,
                                        if j != 0 { 3 } else { 1 },
                                        &mut best,
                                        &mut coding,
                                    )?;
                                }
                                if stage == 0 {
                                    fallback[j] = test.data;
                                } else if stage == 1 {
                                    single[j] = test.data;
                                }
                            }
                            if stage == 0 {
                                unlinked = best.len() as u64;
                            } else if stage == 1 {
                                pairwise = best.len() as u64;
                            }
                        }
                        if (best.len() as u64) < pairwise {
                            uses = 1;
                        }
                    }
                }

                let raw_len = z.frame_content_size(&best)? as u32;
                Ok(FrameOut {
                    best,
                    coding,
                    control,
                    unlinked,
                    pairwise,
                    uses,
                    fine: u32::from(coding == 3),
                    compact: u32::from(coding > 0),
                    raw_len,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let blank = vec![0u8; header_len as usize];
        out.prepare_empty()?;
        out.write_all_bytes(&blank)?;
        for (i, r) in results.into_iter().enumerate() {
            let e = &mut toc[i];
            e.coding = r.coding;
            stats.control += r.control;
            stats.unlinked += r.unlinked;
            stats.pairwise += r.pairwise;
            stats.uses += r.uses;
            stats.fine += r.fine;
            stats.compact += r.compact;
            e.offset = stats.output;
            e.bytes = r.best.len() as u32;
            e.raw = r.raw_len;
            e.packet_crc = checksum(&r.best);
            stats.output += u64::from(e.bytes);
            out.write_all_bytes(&r.best)?;
        }

        let index = build_directory(&options, &toc, true, false, false);
        out.write_header_at_start(&index, stats.output)?;
        Ok(stats)
    }

    /// Parallel WSP4 -> WSP5 footprint quadtree optimizer (100% bit-exact with single-threaded).
    pub fn tree_parallel<W, S, D>(
        out: &mut W,
        source: S,
        z_dec: D,
        opt: &TreeOptions,
    ) -> Result<TreeStats>
    where
        W: StreamSink,
        S: StreamSource,
        D: FrameDecoder,
    {
        let mut d = Decoder::new(source, z_dec)?;
        check(
            d.version() == 4 && (1..=19).contains(&opt.level),
            "Tree optimization requires WSP4 and level 1..19",
        )?;
        let mut toc = d.index().to_vec();
        let options = d.options().clone();
        let grid = Grid::new(&options);
        let header_len = (HEADER_SIZE + ENTRY_SIZE * toc.len()) as u64;
        let mut stats = TreeStats {
            input: header_len,
            spatial: header_len,
            temporal: header_len,
            output: header_len,
            ..TreeStats::default()
        };

        struct TreeJob {
            key: bool,
            lattice: bool,
            coding: u32,
            count: usize,
            raw: Vec<u8>,
            packet: Vec<u8>,
            sites: Frame,
            anchor_idx: usize,
        }

        let mut jobs = Vec::with_capacity(toc.len());
        let mut anchors: Vec<Option<forest::Map>> = vec![None; toc.len()];

        for (i, e) in toc.iter().enumerate() {
            d.decode(i)?;
            let key = e.key as usize == i;
            let sites = if e.lattice {
                if key {
                    d.anchor.sites.clone()
                } else {
                    d.working.sites.clone()
                }
            } else {
                Frame::new()
            };
            if key && e.lattice {
                let split = read_u32(&d.raw, 0) as usize;
                let mut m = forest::Map::new(grid, Vec::new());
                if m.build(&sites, split) {
                    m.mark(&sites, split);
                    anchors[i] = Some(m);
                }
            }
            jobs.push(TreeJob {
                key,
                lattice: e.lattice,
                coding: e.coding,
                count: e.count as usize,
                raw: d.raw.clone(),
                packet: d.packet.clone(),
                sites,
                anchor_idx: e.key as usize,
            });
        }

        let results: Vec<(crate::tree::TreePacketResult, u32)> = jobs
            .into_par_iter()
            .map(|job| -> Result<(crate::tree::TreePacketResult, u32)> {
                let mut z = ZstdCodec::new()?;
                let res = if job.lattice {
                    let anc = if job.key {
                        None
                    } else {
                        anchors[job.anchor_idx].as_ref()
                    };
                    optimize_tree_packet(
                        grid,
                        job.key,
                        job.coding,
                        job.count,
                        &job.raw,
                        &job.packet,
                        &job.sites,
                        anc,
                        opt,
                        &mut z,
                    )?
                } else {
                    let len = job.packet.len() as u64;
                    crate::tree::TreePacketResult {
                        best: job.packet,
                        coding: job.coding,
                        spatial: len,
                        temporal: len,
                        splits: 0,
                        merges: 0,
                        duplicates: 0,
                        tested: 0,
                    }
                };
                let raw_len = z.frame_content_size(&res.best)? as u32;
                Ok((res, raw_len))
            })
            .collect::<Result<Vec<_>>>()?;

        let blank = vec![0u8; header_len as usize];
        out.prepare_empty()?;
        out.write_all_bytes(&blank)?;
        for (i, (res, raw_len)) in results.into_iter().enumerate() {
            let e = &mut toc[i];
            e.coding = res.coding;
            stats.input += u64::from(e.bytes);
            stats.spatial += res.spatial;
            stats.temporal += res.temporal;
            stats.tested += res.tested;
            stats.splits += res.splits;
            stats.merges += res.merges;
            stats.duplicates += res.duplicates;
            stats.trees += u32::from((e.coding & 4) != 0);
            stats.referenced += u32::from((e.coding & 8) != 0);
            stats.detail += u32::from((e.coding & 16) != 0);
            e.offset = stats.output;
            e.bytes = res.best.len() as u32;
            e.raw = raw_len;
            e.packet_crc = checksum(&res.best);
            stats.output += u64::from(e.bytes);
            out.write_all_bytes(&res.best)?;
        }

        let index = build_directory(&options, &toc, true, true, false);
        out.write_header_at_start(&index, stats.output)?;
        Ok(stats)
    }

    /// Parallel WSP5 -> WSP6 interleaved-tree repacker (100% bit-exact with single-threaded).
    pub fn accelerate_parallel<W, S, D>(
        out: &mut W,
        source: S,
        z_dec: D,
        opt: &TreeOptions,
    ) -> Result<FastStats>
    where
        W: StreamSink,
        S: StreamSource,
        D: FrameDecoder,
    {
        let mut d = Decoder::new(source, z_dec)?;
        check(
            d.version() == 5 && (1..=19).contains(&opt.level),
            "Accelerate requires WSP5 and level 1..19",
        )?;
        let mut toc = d.index().to_vec();
        let options = d.options().clone();
        let grid = Grid::new(&options);
        let header_len = (HEADER_SIZE + ENTRY_SIZE * toc.len()) as u64;
        let mut stats = FastStats {
            input: header_len,
            output: header_len,
            ..FastStats::default()
        };

        struct FastJob {
            key: bool,
            coding: u32,
            count: usize,
            raw: Vec<u8>,
            packet: Vec<u8>,
            sites: Frame,
            anchor_idx: usize,
        }

        let mut jobs = Vec::with_capacity(toc.len());
        let mut anchors: Vec<Option<forest::Map>> = vec![None; toc.len()];

        for (i, e) in toc.iter().enumerate() {
            d.decode(i)?;
            let key = e.key as usize == i;
            let sites = if key {
                d.anchor.sites.clone()
            } else {
                d.working.sites.clone()
            };
            if key && e.lattice {
                let bound = read_u32(&d.raw, 0) as usize;
                let mut m = forest::Map::new(grid, Vec::new());
                if m.build(&sites, bound) {
                    m.mark(&sites, bound);
                    anchors[i] = Some(m);
                }
            }
            jobs.push(FastJob {
                key,
                coding: e.coding,
                count: e.count as usize,
                raw: d.raw.clone(),
                packet: d.packet.clone(),
                sites,
                anchor_idx: e.key as usize,
            });
        }

        let results: Vec<(Vec<u8>, u32, bool, u32, u32)> = jobs
            .into_par_iter()
            .map(|job| -> Result<(Vec<u8>, u32, bool, u32, u32)> {
                let mut z = ZstdCodec::new()?;
                let tested = u32::from((job.coding & 4) != 0);
                let prior = if job.key {
                    None
                } else {
                    anchors[job.anchor_idx].as_ref()
                };
                let (best, coding, accel) = accelerate_packet(
                    grid,
                    job.key,
                    job.coding,
                    job.count,
                    &job.raw,
                    &job.packet,
                    &job.sites,
                    prior,
                    opt,
                    &mut z,
                )?;
                let raw_len = z.frame_content_size(&best)? as u32;
                Ok((best, coding, accel, tested, raw_len))
            })
            .collect::<Result<Vec<_>>>()?;

        let blank = vec![0u8; header_len as usize];
        out.prepare_empty()?;
        out.write_all_bytes(&blank)?;
        for (i, (best, coding, accel, tested, raw_len)) in results.into_iter().enumerate() {
            let e = &mut toc[i];
            stats.tested += tested;
            if accel {
                e.coding = coding;
                stats.accelerated += 1;
            }
            stats.input += u64::from(e.bytes);
            e.offset = stats.output;
            e.bytes = best.len() as u32;
            e.raw = raw_len;
            e.packet_crc = checksum(&best);
            stats.output += u64::from(e.bytes);
            out.write_all_bytes(&best)?;
        }

        let index = build_directory(&options, &toc, true, true, true);
        out.write_header_at_start(&index, stats.output)?;
        Ok(stats)
    }
}

/// Convenience `std` + `zstd` wrappers matching the upstream C++ top-level API.
#[cfg(feature = "zstd")]
pub fn encode<W, F>(out: W, options: &Options, count: u32, source: F) -> Result<Stats>
where
    W: std::io::Write + std::io::Seek,
    F: FnMut(u32) -> Result<Drawing>,
{
    let mut sink = WriteSeekSink(out);
    let mut z = crate::codec::ZstdCodec::new()?;
    encode_with(&mut sink, options, count, source, &mut z)
}

#[cfg(feature = "zstd")]
pub fn track<W>(
    out: W,
    input: impl AsRef<std::path::Path>,
    options: &TrackOptions,
) -> Result<TrackStats>
where
    W: std::io::Write + std::io::Seek,
{
    let mut sink = WriteSeekSink(out);
    let source = crate::wire::FileSource::open(input)?;
    let z_dec = crate::codec::ZstdCodec::new()?;
    let mut z_enc = crate::codec::ZstdCodec::new()?;
    track_with(
        &mut sink,
        source,
        z_dec,
        &mut z_enc,
        options,
        None::<fn(u32, &[TrackPoint])>,
    )
}

#[cfg(feature = "zstd")]
pub fn tree<W>(
    out: W,
    input: impl AsRef<std::path::Path>,
    options: &TreeOptions,
) -> Result<TreeStats>
where
    W: std::io::Write + std::io::Seek,
{
    let mut sink = WriteSeekSink(out);
    let source = crate::wire::FileSource::open(input)?;
    let z_dec = crate::codec::ZstdCodec::new()?;
    let mut z_enc = crate::codec::ZstdCodec::new()?;
    tree_with(&mut sink, source, z_dec, &mut z_enc, options)
}

#[cfg(feature = "zstd")]
pub fn accelerate<W>(
    out: W,
    input: impl AsRef<std::path::Path>,
    options: &TreeOptions,
) -> Result<FastStats>
where
    W: std::io::Write + std::io::Seek,
{
    let mut sink = WriteSeekSink(out);
    let source = crate::wire::FileSource::open(input)?;
    let z_dec = crate::codec::ZstdCodec::new()?;
    let mut z_enc = crate::codec::ZstdCodec::new()?;
    accelerate_with(&mut sink, source, z_dec, &mut z_enc, options)
}
