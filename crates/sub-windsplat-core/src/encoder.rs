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
use crate::tracking::{GuidedSearch, Tracking};
use crate::tracking::recode;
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
    let mut anchor_lookup: Option<Lookup> = None;
    let mut votes: Option<Votes> = if o.motion && o.lattice {
        Some(Votes::empty())
    } else {
        None
    };
    let mut key = 0u32;
    let mut planner = lattice::Planner::default();
    let max_level = z.max_level();
    let mut tight_raw = Vec::new();

    let mut emit_packet = |out: &mut W,
                           toc: &mut [Entry],
                           stats: &mut Stats,
                           z: &mut E,
                           i: u32,
                           anchor_index: u32,
                           packet: &[u8]|
     -> Result<()> {
        let mut best_buf = Vec::new();
        if o.tight {
            best_buf.extend_from_slice(packet);
            let raw_len = z.frame_content_size(packet)? as usize;
            if tight_raw.len() < raw_len {
                tight_raw.resize(raw_len, 0);
            }
            z.decompress_exact(packet, &mut tight_raw[..raw_len])?;
            for level in [19, 22] {
                if level == o.level || level > max_level {
                    continue;
                }
                z.compress_into_if_smaller(&tight_raw[..raw_len], level, &mut best_buf)?;
            }
        }
        let best: &[u8] = if best_buf.is_empty() {
            packet
        } else {
            &best_buf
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
                anchor_lookup = None;
                continue;
            }
            if trial {
                let lu = anchor_lookup.as_ref().unwrap();
                v.delta = lattice::delta_with_lookup(
                    o,
                    &layout,
                    &current.sites,
                    &anchor.sites,
                    lu,
                    &patches,
                    z,
                    votes.as_mut(),
                )?;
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
            if is_lattice {
                let mut lu = match anchor_lookup.take() {
                    Some(mut l) => {
                        l.reset(&current.sites);
                        l
                    }
                    None => Lookup::new(grid, &current.sites),
                };
                for j in 0..current.sites.len() {
                    lu.add(&current.sites, j);
                }
                anchor_lookup = Some(lu);
            } else {
                anchor_lookup = None;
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
    let mut votes = Votes::empty();
    let mut track_votes = vec![0u32; 65536];
    let mut track_active = Vec::new();
    let mut prev_lookup: Option<Lookup> = None;

    for i in 0..toc.len() {
        d.decode(i)?;
        let e = &mut toc[i];
        stats.input += u64::from(e.bytes);
        let mut best = d.packet().to_vec();
        let mut control = best.len() as u64;
        let mut unlinked = control;
        let mut pairwise = control;
        let key = e.key as usize == i;

        if !e.lattice {
            tracking.reset();
            previous.clear();
            prev_lookup = None;
        } else {
            let f: Vec<Site> = if key {
                d.anchor.sites.clone()
            } else {
                d.working.sites.clone()
            };
            let raw = d.raw();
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

            let discover = |past_frame: &[Site], past_lookup: &Lookup, votes: &mut Votes| -> Field {
                let mut search = Search::new(&f, past_frame, past_lookup, &l, SIDE);
                votes.reset(past_frame);
                for t in 0..search.field.count {
                    let v = if search.tile_points(t).len() >= 4 {
                        search.motion(t, votes)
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
                let past = prev_lookup.as_mut().unwrap();
                past.reset(&previous);
                for j in 0..previous.len() {
                    past.add(&previous, j);
                }
                coarse = discover(&previous, past, &mut votes);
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
                    past,
                    prior,
                    &coarse,
                    &mut stats,
                    elapsed,
                    prior_ticks,
                );
            }
            if prev_lookup.is_none() {
                prev_lookup = Some(Lookup {
                    g: grid,
                    tiles: Vec::new(),
                    raster: Vec::new(),
                });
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
                    coarse = discover(anchor_sites, ref_lookup, &mut votes);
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
                let gs = [
                    GuidedSearch::new(&l, &f, anchor_sites, ref_lookup, &field, 32),
                    GuidedSearch::new(&l, &f, anchor_sites, ref_lookup, &field, 16),
                ];
                for (j, g) in gs.iter().enumerate() {
                    let test = g.stage0();
                    if test.data != field.data {
                        try_field(test, if j != 0 { 3 } else { 1 }, &mut best, &mut e.coding)?;
                    }
                }
                unlinked = best.len() as u64;
                let mut single: [Vec<u8>; 2] = Default::default();
                for (j, g) in gs.iter().enumerate() {
                    let test = g.run(&pair, &mut track_votes, &mut track_active)?;
                    if test.data != field.data && test.data != g.stage0().data {
                        try_field(&test, if j != 0 { 3 } else { 1 }, &mut best, &mut e.coding)?;
                    }
                    single[j] = test.data;
                }
                pairwise = best.len() as u64;
                for (j, g) in gs.iter().enumerate() {
                    let test = g.run(&tracking, &mut track_votes, &mut track_active)?;
                    if test.data != field.data
                        && test.data != g.stage0().data
                        && test.data != single[j]
                    {
                        try_field(&test, if j != 0 { 3 } else { 1 }, &mut best, &mut e.coding)?;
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
    let mut anchor_storage = Vec::new();
    let mut map_storage = Vec::new();
    let mut models_scratch = Vec::new();

    for (i, e) in toc.iter_mut().enumerate() {
        d.decode(i)?;
        let key = e.key as usize == i;
        if key {
            if let Some(prev) = anchor.take() {
                anchor_storage = prev.tree;
            }
        }
        let original = e.coding;
        let mut spatial_len = d.packet().len() as u64;
        let mut temporal_len = d.packet().len() as u64;
        let best = if e.lattice {
            let f = if key {
                &d.anchor.sites
            } else {
                &d.working.sites
            };
            let raw = d.raw();
            let split = read_u32(raw, 0) as usize;
            if key {
                let mut m = Box::new(forest::Map::new(grid, core::mem::take(&mut anchor_storage)));
                if m.build(f, split) {
                    m.mark(f, split);
                    anchor = Some(m);
                } else {
                    anchor_storage = m.tree;
                }
            }
            let predecoded = if (original & 1) != 0 {
                Some(&d.scratch.residual[..lattice::PLANES * e.count as usize])
            } else {
                None
            };
            let res = optimize_tree_packet(
                grid,
                key,
                original,
                e.count as usize,
                raw,
                d.packet(),
                f,
                anchor.as_deref(),
                predecoded,
                &mut map_storage,
                &mut models_scratch,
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
            d.packet().to_vec()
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
    let mut prior_storage = Vec::new();
    let mut map_storage = Vec::new();
    let mut models_scratch = Vec::new();

    for (i, e) in toc.iter_mut().enumerate() {
        d.decode(i)?;
        let key = e.key as usize == i;
        let f = if key {
            &d.anchor.sites
        } else {
            &d.working.sites
        };
        if key {
            if let Some(prev) = prior.take() {
                prior_storage = prev.tree;
            }
            if e.lattice && d.tree.is_none() {
                let mut m = Box::new(forest::Map::new(grid, core::mem::take(&mut prior_storage)));
                let bound = read_u32(d.raw(), 0) as usize;
                if m.build(f, bound) {
                    m.mark(f, bound);
                    prior = Some(m);
                } else {
                    prior_storage = m.tree;
                }
            }
        }

        let is_tree = (e.coding & 4) != 0;
        if is_tree {
            stats.tested += 1;
        }
        let prior_ref = d.tree.as_deref().or(prior.as_deref());
        let predecoded = if is_tree {
            Some(&d.scratch.residual[..lattice::PLANES * e.count as usize])
        } else {
            None
        };
        let (best, coding, accel) = accelerate_packet(
            grid,
            key,
            e.coding,
            e.count as usize,
            d.raw(),
            d.packet(),
            f,
            prior_ref,
            predecoded,
            &mut map_storage,
            &mut models_scratch,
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
    use alloc::sync::Arc;
    use rayon::prelude::*;

    const MAX_WINDOW_GOPS: usize = 8;
    const MAX_WINDOW_DRAWINGS: usize = 64;
    const ENCODE_WINDOW_BYTES: usize = 64usize << 20;

    /// Compute the end index of the next GOP-aligned streaming window `[start..end)`.
    fn next_gop_window(
        toc: &[Entry],
        start: usize,
        max_gops: usize,
        max_drawings: usize,
    ) -> usize {
        let mut end = start;
        let mut gops = 0usize;
        while end < toc.len() {
            let key = toc[end].key;
            let mut gop_end = end + 1;
            while gop_end < toc.len()
                && toc[gop_end].key == key
                && toc[gop_end].key as usize != gop_end
            {
                gop_end += 1;
            }
            if end > start && (gops >= max_gops || (gop_end - start) > max_drawings) {
                break;
            }
            end = gop_end;
            gops += 1;
        }
        end
    }

    /// Parallel WSP2/WSP3 encode with bounded O(GOP) streaming windows and thread-local scratch reuse.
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

        let mut z = ZstdCodec::new()?;
        let max_level = z.max_level();
        let mut planner = lattice::Planner::default();
        let mut tight_raw = Vec::new();

        struct AnchorFrame {
            spatial: bool,
            lattice: bool,
            sites: Frame,
            lookup: Option<Lookup>,
            records: Vec<u8>,
        }

        let mut anchor: Option<AnchorFrame> = None;
        let mut key = 0u32;
        let mut force_key = false;

        let mut emit_packet = |out: &mut W,
                               toc: &mut [Entry],
                               stats: &mut Stats,
                               z: &mut ZstdCodec,
                               i: u32,
                               anchor_index: u32,
                               packet: &[u8]|
         -> Result<()> {
            let mut best_buf = Vec::new();
            if o.tight {
                best_buf.extend_from_slice(packet);
                let raw_len = z.frame_content_size(packet)? as usize;
                if tight_raw.len() < raw_len {
                    tight_raw.resize(raw_len, 0);
                }
                z.decompress_exact(packet, &mut tight_raw[..raw_len])?;
                for level in [19, 22] {
                    if level == o.level || level > max_level {
                        continue;
                    }
                    z.compress_into_if_smaller(&tight_raw[..raw_len], level, &mut best_buf)?;
                }
            }
            let best: &[u8] = if best_buf.is_empty() { packet } else { &best_buf };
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

        let mut win_start = 0usize;
        while win_start < count as usize {
            let mut drawings = Vec::new();
            let mut batch_bytes = 0usize;
            while win_start + drawings.len() < count as usize
                && drawings.len() < MAX_WINDOW_DRAWINGS
                && (drawings.is_empty() || batch_bytes < ENCODE_WINDOW_BYTES)
            {
                let idx = win_start + drawings.len();
                let a = source(idx as u32)?;
                validate_timing(
                    &a.timing,
                    if idx > 0 { Some(&toc[idx - 1]) } else { None },
                )?;
                check(
                    !a.records.is_empty()
                        && a.records.len() % stride == 0
                        && (a.records.len() / stride) <= MAX_RECORDS as usize,
                    "Record count out of range",
                )?;
                toc[idx].timing = a.timing;
                toc[idx].count = (a.records.len() / stride) as u32;
                batch_bytes += a.records.len();
                drawings.push(a);
            }
            let batch_len = drawings.len();

            let mut prepared: Vec<Prepared> = drawings
                .into_par_iter()
                .map_init(ZstdCodec::new, |z_res, a| -> Result<Prepared> {
                    let z_loc = match z_res {
                        Ok(z) => z,
                        Err(e) => return Err(e.clone()),
                    };
                    let crc = checksum(&a.records);
                    let mut sites = Frame::new();
                    let mut patches = Vec::new();
                    let is_spatial = o.stride == 16
                        && register_pose(&a.records, grid, &mut sites, &mut patches);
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
                        lattice::packet(l, &l.raw, &[], &patches, z_loc, o.level)?
                    } else if is_spatial {
                        let empty = Frame::new();
                        encode_spatial(o.motion, grid, &sites, &empty, &patches, z_loc, o.level)?
                            .key
                    } else {
                        sites.clear();
                        encode_ordered(&a.records, &[], stride, z_loc, o.level)?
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

            let mut pos = 0usize;
            while pos < batch_len {
                let i = win_start + pos;
                let scheduled = o.plan && prepared[pos].lattice;
                if !scheduled || prepared[pos].cut || planner.full() {
                    planner.flush(|idx, anc, pkt| {
                        emit_packet(out, &mut toc, &mut stats, &mut z, idx, anc, pkt)
                    })?;
                }
                if scheduled {
                    let p = &mut prepared[pos];
                    toc[i].crc = p.crc;
                    toc[i].spatial = p.spatial;
                    toc[i].lattice = p.lattice;
                    if p.spatial {
                        stats.spatial += 1;
                    }
                    stats.intra += p.key_packet.len() as u64;
                    let key_packet = core::mem::take(&mut p.key_packet);
                    let sites = core::mem::take(&mut p.sites);
                    planner.append_parallel(
                        o,
                        i as u32,
                        key_packet,
                        sites,
                        p.layout.as_ref().unwrap(),
                        &p.patches,
                    )?;
                    key = i as u32;
                    anchor = None;
                    force_key = false;
                    pos += 1;
                    continue;
                }

                let trial = !force_key
                    && i > 0
                    && !prepared[pos].cut
                    && (i as u32 - key) < o.group
                    && anchor.as_ref().is_some_and(|a| {
                        a.spatial == prepared[pos].spatial && a.lattice == prepared[pos].lattice
                    });

                if !trial {
                    force_key = false;
                    key = i as u32;
                    let p = &mut prepared[pos];
                    toc[i].crc = p.crc;
                    toc[i].spatial = p.spatial;
                    toc[i].lattice = p.lattice;
                    if p.spatial {
                        stats.spatial += 1;
                    }
                    stats.intra += p.key_packet.len() as u64;
                    emit_packet(out, &mut toc, &mut stats, &mut z, key, key, &p.key_packet)?;
                    let sites = core::mem::take(&mut p.sites);
                    let lookup = if p.lattice {
                        let mut lu = Lookup::new(grid, &sites);
                        for j in 0..sites.len() {
                            lu.add(&sites, j);
                        }
                        Some(lu)
                    } else {
                        None
                    };
                    anchor = Some(AnchorFrame {
                        spatial: p.spatial,
                        lattice: p.lattice,
                        sites,
                        lookup,
                        records: core::mem::take(&mut p.records),
                    });
                    pos += 1;
                } else {
                    let anc = anchor.as_ref().unwrap();
                    let mut batch_end = pos;
                    while batch_end < batch_len
                        && ((win_start + batch_end) as u32 - key) < o.group
                        && !prepared[batch_end].cut
                        && prepared[batch_end].spatial == anc.spatial
                        && prepared[batch_end].lattice == anc.lattice
                    {
                        batch_end += 1;
                    }

                    let deltas: Vec<Vec<u8>> = (pos..batch_end)
                        .into_par_iter()
                        .map_init(
                            || {
                                let z_loc = ZstdCodec::new();
                                let v_loc = if o.motion && anc.lattice {
                                    Some(Votes::empty())
                                } else {
                                    None
                                };
                                (z_loc, v_loc)
                            },
                            |(z_res, votes_opt), k| -> Result<Vec<u8>> {
                                let z_loc = match z_res {
                                    Ok(z) => z,
                                    Err(e) => return Err(e.clone()),
                                };
                                let pk = &prepared[k];
                                if pk.lattice {
                                    lattice::delta_with_lookup(
                                        o,
                                        pk.layout.as_ref().unwrap(),
                                        &pk.sites,
                                        &anc.sites,
                                        anc.lookup.as_ref().unwrap(),
                                        &pk.patches,
                                        z_loc,
                                        votes_opt.as_mut(),
                                    )
                                } else if pk.spatial {
                                    Ok(encode_spatial(
                                        o.motion,
                                        grid,
                                        &pk.sites,
                                        &anc.sites,
                                        &pk.patches,
                                        z_loc,
                                        o.level,
                                    )?
                                    .delta)
                                } else {
                                    encode_ordered(
                                        &pk.records,
                                        &anc.records,
                                        stride,
                                        z_loc,
                                        o.level,
                                    )
                                }
                            },
                        )
                        .collect::<Result<Vec<_>>>()?;

                    let mut next_pos = batch_end;
                    for (offset, delta_pkt) in deltas.into_iter().enumerate() {
                        let k = pos + offset;
                        let gk = win_start + k;
                        let pk = &prepared[k];
                        let use_delta =
                            !delta_pkt.is_empty() && delta_pkt.len() + 16 < pk.key_packet.len();
                        if !use_delta {
                            // Promote `k` directly to a keyframe without recomputing the losing delta.
                            force_key = true;
                            next_pos = k;
                            break;
                        }
                        toc[gk].crc = pk.crc;
                        toc[gk].spatial = pk.spatial;
                        toc[gk].lattice = pk.lattice;
                        if pk.spatial {
                            stats.spatial += 1;
                        }
                        stats.intra += pk.key_packet.len() as u64;
                        emit_packet(out, &mut toc, &mut stats, &mut z, gk as u32, key, &delta_pkt)?;
                    }
                    pos = next_pos;
                }
            }
            win_start += batch_len;
        }

        planner.flush(|idx, anc, pkt| {
            emit_packet(out, &mut toc, &mut stats, &mut z, idx, anc, pkt)
        })?;
        let index = build_directory(o, &toc, false, false, false);
        out.write_header_at_start(&index, stats.encoded)?;
        Ok(stats)
    }

    /// Parallel WSP3 -> WSP4 tracking optimizer with GOP-windowed streaming,
    /// parallelized `Layout::prepare` + adjacent `Search::motion`, and `map_init` scratch reuse.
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
        let blank = vec![0u8; header_len as usize];
        out.prepare_empty()?;
        out.write_all_bytes(&blank)?;

        let mut tracking = Tracking::default();
        let mut prev_frame: Option<Arc<Frame>> = None;
        let mut prev_lookup: Option<Arc<Lookup>> = None;

        struct DecodedFrame {
            index: usize,
            key: bool,
            key_idx: u32,
            lattice: bool,
            split: usize,
            orig_packet: Vec<u8>,
            sites: Option<Arc<Frame>>,
            field: Field,
            patches: Vec<u8>,
            need_lookup: bool,
            is_cut: bool,
        }

        struct FrameJob {
            index: usize,
            key: bool,
            key_idx: u32,
            lattice: bool,
            orig_packet: Vec<u8>,
            sites: Option<Arc<Frame>>,
            anchor_sites: Option<Arc<Frame>>,
            anchor_lookup: Option<Arc<Lookup>>,
            field: Field,
            coarse: Field,
            patches: Vec<u8>,
            layout: Option<Layout>,
            tracking_snapshot: Tracking,
        }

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

        let mut win_start = 0usize;
        while win_start < toc.len() {
            let win_end = next_gop_window(&toc, win_start, MAX_WINDOW_GOPS, MAX_WINDOW_DRAWINGS);
            let win_len = win_end - win_start;

            // Stage A: Decode current GOP window sequentially.
            let mut decoded = Vec::with_capacity(win_len);
            for i in win_start..win_end {
                d.decode(i)?;
                let e = toc[i];
                stats.input += u64::from(e.bytes);
                let key = e.key as usize == i;
                let is_cut = cuts.binary_search(&e.timing.frame).is_ok();
                if !e.lattice {
                    decoded.push(DecodedFrame {
                        index: i,
                        key,
                        key_idx: e.key,
                        lattice: false,
                        split: 0,
                        orig_packet: d.packet().to_vec(),
                        sites: None,
                        field: Field::new(grid, SIDE),
                        patches: Vec::new(),
                        need_lookup: false,
                        is_cut,
                    });
                    continue;
                }

                let sites = Arc::new(if key {
                    d.anchor.sites.clone()
                } else {
                    d.working.sites.clone()
                });
                let raw = d.raw();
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

                let is_key_with_deltas =
                    key && i + 1 < toc.len() && toc[i + 1].key as usize == i;
                let feeds_next = i + 1 < toc.len()
                    && toc[i + 1].lattice
                    && cuts.binary_search(&toc[i + 1].timing.frame).is_err();

                decoded.push(DecodedFrame {
                    index: i,
                    key,
                    key_idx: e.key,
                    lattice: true,
                    split,
                    orig_packet: d.packet().to_vec(),
                    sites: Some(sites),
                    field,
                    patches,
                    need_lookup: is_key_with_deltas || feeds_next,
                    is_cut,
                });
            }

            // Stage B1: Parallel Layout::prepare and Lookup construction across the window.
            let prepped: Vec<(Option<Layout>, Option<Arc<Lookup>>)> = decoded
                .par_iter()
                .map(|df| -> Result<(Option<Layout>, Option<Arc<Lookup>>)> {
                    if !df.lattice {
                        return Ok((None, None));
                    }
                    let sites = df.sites.as_ref().unwrap();
                    let mut l = Layout::new(grid, sites.len());
                    check(l.prepare(sites) && l.split == df.split, "Inconsistent lattice")?;
                    let lu = if df.need_lookup {
                        let mut lookup = Lookup::new(grid, sites);
                        for j in 0..sites.len() {
                            lookup.add(sites, j);
                        }
                        Some(Arc::new(lookup))
                    } else {
                        None
                    };
                    Ok((Some(l), lu))
                })
                .collect::<Result<Vec<_>>>()?;

            let mut layouts: Vec<Option<Layout>> = Vec::with_capacity(win_len);
            let mut lookups: Vec<Option<Arc<Lookup>>> = Vec::with_capacity(win_len);
            for (l, lu) in prepped {
                layouts.push(l);
                lookups.push(lu);
            }

            // Stage B2: Parallel adjacent-frame Search::motion (`discover`) across the window.
            let prev_frame_ref = prev_frame.as_deref();
            let prev_lookup_ref = prev_lookup.as_deref();
            let adjacent_coarse: Vec<Option<Field>> = (0..win_len)
                .into_par_iter()
                .map_init(Votes::empty, |votes, local| {
                    let df = &decoded[local];
                    if !df.lattice || df.is_cut {
                        return None;
                    }
                    let (pf, pl) = if local == 0 {
                        (prev_frame_ref?, prev_lookup_ref?)
                    } else {
                        (
                            decoded[local - 1].sites.as_deref()?,
                            lookups[local - 1].as_deref()?,
                        )
                    };
                    let f = df.sites.as_deref()?;
                    let l = layouts[local].as_ref()?;
                    let mut search = Search::new(f, pf, pl, l, SIDE);
                    votes.reset(pf);
                    for t in 0..search.field.count {
                        let v = if search.tile_points(t).len() >= 4 {
                            search.motion(t, votes)
                        } else {
                            Vec2::default()
                        };
                        search.field.put_vector(t, v, 0);
                    }
                    Some(search.field)
                })
                .collect();

            // Stage C: Lightweight sequential tracking.advance chain over the window.
            let mut jobs = Vec::with_capacity(win_len);
            let mut cur_anchor_sites: Option<Arc<Frame>> = None;
            let mut cur_anchor_lookup: Option<Arc<Lookup>> = None;

            for (local, (df, (layout, coarse_opt))) in decoded
                .into_iter()
                .zip(layouts.into_iter().zip(adjacent_coarse))
                .enumerate()
            {
                let i = df.index;
                let lu = lookups[local].take();
                if !df.lattice {
                    tracking.reset();
                    prev_frame = None;
                    prev_lookup = None;
                    cur_anchor_sites = None;
                    cur_anchor_lookup = None;
                    jobs.push(FrameJob {
                        index: i,
                        key: df.key,
                        key_idx: df.key_idx,
                        lattice: false,
                        orig_packet: df.orig_packet,
                        sites: None,
                        anchor_sites: None,
                        anchor_lookup: None,
                        field: df.field,
                        coarse: Field::new(grid, SIDE),
                        patches: Vec::new(),
                        layout: None,
                        tracking_snapshot: Tracking::default(),
                    });
                    continue;
                }

                let sites = df.sites.unwrap();
                let coarse = if prev_frame.is_none() || df.is_cut {
                    tracking.first(&sites, i as u32);
                    stats.longest = stats.longest.max(1);
                    Field::new(grid, SIDE)
                } else {
                    let c = coarse_opt.unwrap();
                    let prior = if !df.key && df.key_idx as usize == i - 1 {
                        &df.field
                    } else {
                        &c
                    };
                    let elapsed = toc[i - 1].timing.hold;
                    let prior_ticks = if i > 1 { toc[i - 2].timing.hold } else { 1 };
                    tracking.advance(
                        &sites,
                        i as u32,
                        prev_frame.as_deref().unwrap(),
                        prev_lookup.as_deref().unwrap(),
                        prior,
                        &c,
                        &mut stats,
                        elapsed,
                        prior_ticks,
                    );
                    c
                };
                if df.key {
                    tracking.mark_key();
                    cur_anchor_sites = Some(Arc::clone(&sites));
                    cur_anchor_lookup = lu.as_ref().map(Arc::clone);
                }
                if let Some(ref mut obs) = observe {
                    let observation: Vec<TrackPoint> = tracking
                        .tracks
                        .iter()
                        .enumerate()
                        .map(|(j, t)| TrackPoint {
                            id: t.id,
                            age: t.life,
                            x: sites[j].p.x,
                            y: sites[j].p.y,
                        })
                        .collect();
                    obs(toc[i].timing.frame, &observation);
                }

                let snap = if df.key {
                    Tracking::default()
                } else {
                    tracking.clone()
                };
                let (anc_sites, anc_lu) = if df.key {
                    (None, None)
                } else {
                    (
                        cur_anchor_sites.as_ref().map(Arc::clone),
                        cur_anchor_lookup.as_ref().map(Arc::clone),
                    )
                };
                prev_frame = Some(Arc::clone(&sites));
                prev_lookup = lu;

                jobs.push(FrameJob {
                    index: i,
                    key: df.key,
                    key_idx: df.key_idx,
                    lattice: true,
                    orig_packet: df.orig_packet,
                    sites: Some(sites),
                    anchor_sites: anc_sites,
                    anchor_lookup: anc_lu,
                    field: df.field,
                    coarse,
                    patches: df.patches,
                    layout,
                    tracking_snapshot: snap,
                });
            }

            // Stage D: Parallel Phase-2 guided field trials & Zstd recode with thread-local scratch.
            let results: Vec<FrameOut> = jobs
                .into_par_iter()
                .map_init(
                    || (ZstdCodec::new(), Votes::empty(), vec![0u32; 65536], Vec::new()),
                    |(z_res, votes, track_votes, track_active), job| -> Result<FrameOut> {
                        let z = match z_res {
                            Ok(z) => z,
                            Err(e) => return Err(e.clone()),
                        };
                        let mut best = job.orig_packet;
                        let mut coding = 0u32;
                        let mut control = best.len() as u64;
                        let mut unlinked = control;
                        let mut pairwise = control;
                        let mut uses = 0u32;

                        if job.lattice {
                            let l = job.layout.as_ref().unwrap();
                            let f = job.sites.as_deref().unwrap();
                            let anchor_sites = job.anchor_sites.as_deref();
                            let ref_lookup = job.anchor_lookup.as_deref();

                            let mut try_field = |test: &Field,
                                                 cand_coding: u32,
                                                 best: &mut Vec<u8>,
                                                 coding: &mut u32|
                             -> Result<()> {
                                let data = if !job.key {
                                    lattice::residuals(
                                        f,
                                        l,
                                        anchor_sites.unwrap(),
                                        ref_lookup.unwrap(),
                                        test,
                                    )
                                } else {
                                    Vec::new()
                                };
                                let res_slice = if job.key { &l.raw } else { &data };
                                let field_slice: &[u8] = if job.key { &[] } else { &test.data };
                                let packet =
                                    recode(l, res_slice, field_slice, &job.patches, z, opt)?;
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
                                let anc = anchor_sites.unwrap();
                                let rl = ref_lookup.unwrap();
                                let mut pair = Tracking::default();
                                pair.first(anc, job.key_idx);
                                pair.mark_key();
                                let mut ignored = TrackStats::default();
                                let coarse = if job.key_idx as usize != job.index - 1 {
                                    let mut search = Search::new(f, anc, rl, l, SIDE);
                                    votes.reset(anc);
                                    for t in 0..search.field.count {
                                        let v = if search.tile_points(t).len() >= 4 {
                                            search.motion(t, votes)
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
                                    f,
                                    job.index as u32,
                                    anc,
                                    rl,
                                    &job.field,
                                    &coarse,
                                    &mut ignored,
                                    1,
                                    1,
                                );
                                let gs = [
                                    GuidedSearch::new(l, f, anc, rl, &job.field, 32),
                                    GuidedSearch::new(l, f, anc, rl, &job.field, 16),
                                ];
                                for (j, g) in gs.iter().enumerate() {
                                    let test = g.stage0();
                                    if test.data != job.field.data {
                                        try_field(
                                            test,
                                            if j != 0 { 3 } else { 1 },
                                            &mut best,
                                            &mut coding,
                                        )?;
                                    }
                                }
                                unlinked = best.len() as u64;
                                let mut single: [Vec<u8>; 2] = Default::default();
                                for (j, g) in gs.iter().enumerate() {
                                    let test = g.run(&pair, track_votes, track_active)?;
                                    if test.data != job.field.data && test.data != g.stage0().data {
                                        try_field(
                                            &test,
                                            if j != 0 { 3 } else { 1 },
                                            &mut best,
                                            &mut coding,
                                        )?;
                                    }
                                    single[j] = test.data;
                                }
                                pairwise = best.len() as u64;
                                for (j, g) in gs.iter().enumerate() {
                                    let test =
                                        g.run(&job.tracking_snapshot, track_votes, track_active)?;
                                    if test.data != job.field.data
                                        && test.data != g.stage0().data
                                        && test.data != single[j]
                                    {
                                        try_field(
                                            &test,
                                            if j != 0 { 3 } else { 1 },
                                            &mut best,
                                            &mut coding,
                                        )?;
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
                    },
                )
                .collect::<Result<Vec<_>>>()?;

            // Stage E: Emit window results deterministically and drop window state.
            for (offset, r) in results.into_iter().enumerate() {
                let e = &mut toc[win_start + offset];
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

            win_start = win_end;
        }

        let index = build_directory(&options, &toc, true, false, false);
        out.write_header_at_start(&index, stats.output)?;
        Ok(stats)
    }

    /// Parallel WSP4 -> WSP5 footprint quadtree optimizer with GOP-windowed streaming,
    /// pre-decoded residual forwarding, and thread-local scratch reuse.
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
        let blank = vec![0u8; header_len as usize];
        out.prepare_empty()?;
        out.write_all_bytes(&blank)?;

        struct TreeJob {
            key: bool,
            optimize: bool,
            coding: u32,
            count: usize,
            raw: Vec<u8>,
            packet: Vec<u8>,
            sites: Frame,
            residual: Vec<u8>,
            anchor: Option<Arc<forest::Map>>,
        }

        let mut win_start = 0usize;
        while win_start < toc.len() {
            let win_end = next_gop_window(&toc, win_start, MAX_WINDOW_GOPS, MAX_WINDOW_DRAWINGS);
            let mut jobs = Vec::with_capacity(win_end - win_start);
            let mut cur_anchor: Option<Arc<forest::Map>> = None;

            for i in win_start..win_end {
                d.decode(i)?;
                let e = toc[i];
                let key = e.key as usize == i;
                let optimize = e.lattice && (e.coding & 1) != 0;
                if key {
                    cur_anchor = None;
                    if e.lattice {
                        let mut any_delta_opt = false;
                        let mut j = i + 1;
                        while j < win_end && toc[j].key as usize == i {
                            any_delta_opt |= toc[j].lattice && (toc[j].coding & 1) != 0;
                            j += 1;
                        }
                        if any_delta_opt {
                            let split = read_u32(d.raw(), 0) as usize;
                            let mut m = forest::Map::new(grid, Vec::new());
                            if m.build(&d.anchor.sites, split) {
                                m.mark(&d.anchor.sites, split);
                                cur_anchor = Some(Arc::new(m));
                            }
                        }
                    }
                }
                if optimize {
                    let n = e.count as usize;
                    let sites = if key {
                        d.anchor.sites.clone()
                    } else {
                        d.working.sites.clone()
                    };
                    let residual = d.scratch.residual[..lattice::PLANES * n].to_vec();
                    jobs.push(TreeJob {
                        key,
                        optimize: true,
                        coding: e.coding,
                        count: n,
                        raw: d.raw().to_vec(),
                        packet: d.packet().to_vec(),
                        sites,
                        residual,
                        anchor: if key { None } else { cur_anchor.clone() },
                    });
                } else {
                    jobs.push(TreeJob {
                        key,
                        optimize: false,
                        coding: e.coding,
                        count: e.count as usize,
                        raw: Vec::new(),
                        packet: d.packet().to_vec(),
                        sites: Frame::new(),
                        residual: Vec::new(),
                        anchor: None,
                    });
                }
            }

            let results: Vec<(crate::tree::TreePacketResult, u32)> = jobs
                .into_par_iter()
                .map_init(
                    || (ZstdCodec::new(), Vec::new(), Vec::new()),
                    |(z_res, map_storage, models_scratch), job| -> Result<(crate::tree::TreePacketResult, u32)> {
                        let z = match z_res {
                            Ok(z) => z,
                            Err(e) => return Err(e.clone()),
                        };
                        let res = if job.optimize {
                            optimize_tree_packet(
                                grid,
                                job.key,
                                job.coding,
                                job.count,
                                &job.raw,
                                &job.packet,
                                &job.sites,
                                job.anchor.as_deref(),
                                Some(&job.residual),
                                map_storage,
                                models_scratch,
                                opt,
                                z,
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
                    },
                )
                .collect::<Result<Vec<_>>>()?;

            for (offset, (res, raw_len)) in results.into_iter().enumerate() {
                let e = &mut toc[win_start + offset];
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

            win_start = win_end;
        }

        let index = build_directory(&options, &toc, true, true, false);
        out.write_header_at_start(&index, stats.output)?;
        Ok(stats)
    }

    /// Parallel WSP5 -> WSP6 interleaved-tree repacker with GOP-windowed streaming,
    /// pre-decoded residual forwarding, passthrough zero-clone, and thread-local scratch reuse.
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
        let blank = vec![0u8; header_len as usize];
        out.prepare_empty()?;
        out.write_all_bytes(&blank)?;

        struct FastJob {
            key: bool,
            coding: u32,
            count: usize,
            raw: Vec<u8>,
            packet: Vec<u8>,
            sites: Frame,
            residual: Vec<u8>,
            prior: Option<Arc<forest::Map>>,
        }

        let mut win_start = 0usize;
        while win_start < toc.len() {
            let win_end = next_gop_window(&toc, win_start, MAX_WINDOW_GOPS, MAX_WINDOW_DRAWINGS);
            let mut jobs = Vec::with_capacity(win_end - win_start);
            let mut cur_prior: Option<Arc<forest::Map>> = None;

            for i in win_start..win_end {
                d.decode(i)?;
                let e = toc[i];
                let key = e.key as usize == i;
                let is_tree = (e.coding & 4) != 0;
                if key {
                    cur_prior = None;
                    if e.lattice {
                        let mut any_delta_tree = false;
                        let mut j = i + 1;
                        while j < win_end && toc[j].key as usize == i {
                            any_delta_tree |= (toc[j].coding & 4) != 0;
                            j += 1;
                        }
                        if any_delta_tree {
                            if let Some(ref tr) = d.tree {
                                cur_prior = Some(Arc::new((**tr).clone()));
                            } else {
                                let bound = read_u32(d.raw(), 0) as usize;
                                let mut m = forest::Map::new(grid, Vec::new());
                                if m.build(&d.anchor.sites, bound) {
                                    m.mark(&d.anchor.sites, bound);
                                    cur_prior = Some(Arc::new(m));
                                }
                            }
                        }
                    }
                }

                if is_tree {
                    let n = e.count as usize;
                    let sites = if key {
                        d.anchor.sites.clone()
                    } else {
                        d.working.sites.clone()
                    };
                    let residual = d.scratch.residual[..lattice::PLANES * n].to_vec();
                    jobs.push(FastJob {
                        key,
                        coding: e.coding,
                        count: n,
                        raw: d.raw().to_vec(),
                        packet: d.packet().to_vec(),
                        sites,
                        residual,
                        prior: if key { None } else { cur_prior.clone() },
                    });
                } else {
                    // Passthrough non-tree packet: skip cloning sites, raw, and residuals.
                    jobs.push(FastJob {
                        key,
                        coding: e.coding,
                        count: e.count as usize,
                        raw: Vec::new(),
                        packet: d.packet().to_vec(),
                        sites: Frame::new(),
                        residual: Vec::new(),
                        prior: None,
                    });
                }
            }

            let results: Vec<(Vec<u8>, u32, bool, u32, u32)> = jobs
                .into_par_iter()
                .map_init(
                    || (ZstdCodec::new(), Vec::new(), Vec::new()),
                    |(z_res, map_storage, models_scratch), job| -> Result<(Vec<u8>, u32, bool, u32, u32)> {
                        let z = match z_res {
                            Ok(z) => z,
                            Err(e) => return Err(e.clone()),
                        };
                        let tested = u32::from((job.coding & 4) != 0);
                        let (best, coding, accel) = if tested != 0 {
                            accelerate_packet(
                                grid,
                                job.key,
                                job.coding,
                                job.count,
                                &job.raw,
                                &job.packet,
                                &job.sites,
                                job.prior.as_deref(),
                                Some(&job.residual),
                                map_storage,
                                models_scratch,
                                opt,
                                z,
                            )?
                        } else {
                            (job.packet, job.coding, false)
                        };
                        let raw_len = z.frame_content_size(&best)? as u32;
                        Ok((best, coding, accel, tested, raw_len))
                    },
                )
                .collect::<Result<Vec<_>>>()?;

            for (offset, (best, coding, accel, tested, raw_len)) in results.into_iter().enumerate() {
                let e = &mut toc[win_start + offset];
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

            win_start = win_end;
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
