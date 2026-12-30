//! FLX2: experimental, lossless, slice-backed animation codec.
//! The directory has the WSP row layout but a distinct magic and packet grammar.
//! All coordinates, attributes and IEEE-754 payload bits survive unchanged.
use crate::error::{check, Error, Result};
use crate::wire::{build_directory, read_u32, set_u32, validate_options, validate_timing};
use crate::{
    checksum, Drawing, Entry, FrameDecoder, Options, Timing, ZstdCodec, ENTRY_SIZE, HEADER_SIZE,
    MAX_DRAWINGS, MAX_RECORDS,
};
use alloc::{sync::Arc, vec, vec::Vec};

#[cfg(feature = "rayon")]
mod batch;
#[cfg(feature = "rayon")]
pub use batch::visit_wsp_parallel;
mod entropy;
mod motion;
mod patch;
mod planes;
mod relief;
mod reuse;
mod scan;
mod vertex;
mod wide;

const RAW: u32 = 0;
const ORDERED: u32 = 1;
const RELIEF: u32 = 2;
const WIDE: u32 = 3;
const SCAN: u32 = 4;

const REPEAT: u32 = 5;
const RUNS: u32 = 6;
const MOTION: u32 = 7;
const PATCH: u32 = 8;
const VERTEX: u32 = 9;

/// Pack fitted drawings without changing the bytes or order. Every source cut
/// begins an independent group; individual packets may also be independent.
pub fn encode(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, false)
}

/// Compress up to 32 packets concurrently, then write them in drawing order.
/// There are no dependencies on earlier compressed outputs.
#[cfg(feature = "rayon")]
pub fn encode_parallel(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, true)
}

fn encode_impl(o: &Options, drawings: &[Drawing], parallel: bool) -> Result<Vec<u8>> {
    validate_options(o)?;
    check(
        !drawings.is_empty() && drawings.len() <= MAX_DRAWINGS as usize,
        "Flux drawing count",
    )?;
    let size = HEADER_SIZE + drawings.len() * ENTRY_SIZE;
    let mut data = vec![0; size];
    let mut toc = Vec::with_capacity(drawings.len());
    let mut key = 0;
    let w = o.stride as usize;
    for (i, d) in drawings.iter().enumerate() {
        validate_timing(&d.timing, toc.last())?;
        let len = d.records.len();
        check(
            len > 0 && len.is_multiple_of(w) && len / w <= MAX_RECORDS as usize,
            "Flux record count",
        )?;
        if d.cut || i - key >= o.group as usize {
            key = i
        }
        toc.push(Entry {
            timing: d.timing,
            count: (len / w) as u32,
            key: key as u32,
            raw: len as u32,
            ..Entry::default()
        });
    }
    let mut z = ZstdCodec::new()?;
    let prior = relief::learn(o, drawings, &mut z, &mut data)?;
    let extra = data.len() - size;
    let pack = |i: usize, e: &Entry, z: &mut ZstdCodec| {
        let base = if i == e.key as usize {
            &[][..]
        } else {
            drawings[e.key as usize].records.as_slice()
        };
        compress(&drawings[i].records, base, o, z, &prior)
    };
    let mut emit = |i: usize, e: &mut Entry, (coding, packet, depends): (u32, Vec<u8>, bool)| {
        if !depends {
            e.key = i as u32
        }
        e.coding = coding;
        e.bytes = packet.len() as u32;
        e.offset = data.len() as u64;
        e.crc = checksum(&drawings[i].records);
        e.packet_crc = checksum(&packet);
        data.extend_from_slice(&packet);
    };
    for (batch, entries) in toc.chunks_mut(32).enumerate() {
        let start = batch * 32;
        #[cfg(feature = "rayon")]
        if parallel {
            use rayon::prelude::*;
            let packets: Result<Vec<_>> = entries
                .par_iter()
                .enumerate()
                .map_init(ZstdCodec::new, |z, (j, e)| {
                    pack(start + j, e, z.as_mut().map_err(|e| e.clone())?)
                })
                .collect();
            for (j, (e, p)) in entries.iter_mut().zip(packets?).enumerate() {
                emit(start + j, e, p)
            }
            continue;
        }
        #[cfg(not(feature = "rayon"))]
        let _ = parallel;
        for (j, e) in entries.iter_mut().enumerate() {
            let packet = pack(start + j, e, &mut z)?;
            emit(start + j, e, packet)
        }
    }
    let mut header = build_directory(o, &toc, false, false, false);
    header[..4].copy_from_slice(b"FLX2");
    set_u32(&mut header, 36, 0);
    set_u32(&mut header, 32, extra as u32);
    let mut c = crc32fast::Hasher::new();
    c.update(&header);
    c.update(&data[size..size + extra]);
    let crc = c.finalize();
    set_u32(&mut header, 36, crc);
    data[..size].copy_from_slice(&header);
    Ok(data)
}

fn compress(
    src: &[u8],
    base: &[u8],
    o: &Options,
    z: &mut ZstdCodec,
    prior: &[u32],
) -> Result<(u32, Vec<u8>, bool)> {
    if src == base {
        return Ok((REPEAT, vec![0], true));
    }
    let w = o.stride as usize;
    let runs = if base.is_empty() {
        Vec::new()
    } else {
        reuse::encode(src, base, w, z)?
    };
    if !runs.is_empty() && runs.len() * 16 < src.len() {
        return Ok((RUNS, runs, true));
    }
    let (mut coding, mut packet) = if w == 16 {
        (RELIEF, relief::encode(src, o, z, prior)?)
    } else {
        (WIDE, wide::encode(src, base, z)?)
    };
    let mut depends = coding == WIDE && !base.is_empty();
    if packet.is_empty() && w == 32 {
        coding = VERTEX;
        packet = vertex::encode(src, base, z)?;
        depends = !base.is_empty();
    }
    if packet.is_empty() && w == 32 {
        coding = PATCH;
        (packet, depends) = patch::encode(src, base, z)?;
    }
    if packet.is_empty() && w == 32 && base.is_empty() {
        coding = SCAN;
        packet = scan::encode(src, z)?;
    }
    if coding == PATCH && !base.is_empty() {
        let candidate = motion::encode(src, base, z)?;
        if !candidate.is_empty() && (packet.is_empty() || candidate.len() < packet.len()) {
            coding = MOTION;
            packet = candidate;
            depends = true;
        }
    }
    if packet.is_empty() {
        coding = ORDERED;
        (packet, depends) = planes::encode(src, base, w, z)?;
    }
    if !runs.is_empty() && runs.len() < packet.len() {
        return Ok((RUNS, runs, true));
    }
    if packet.len() >= src.len() {
        return Ok((RAW, src.to_vec(), false));
    }
    Ok((coding, packet, depends))
}

/// A random access reader with one cached independent drawing.
pub struct Decoder<'a> {
    data: &'a [u8],
    options: Options,
    toc: Arc<Vec<Entry>>,
    z: ZstdCodec,
    cached: Option<usize>,
    prior: Arc<Vec<u32>>,
    surface: relief::Scratch,
    anchor: Vec<u8>,
    out: Vec<u8>,
}
impl<'a> Decoder<'a> {
    /// Validate the complete directory before allocating any drawing buffers.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        check(
            data.len() >= HEADER_SIZE && matches!(&data[..4], b"FLX1" | b"FLX2"),
            "Flux header",
        )?;
        let n = read_u32(data, 4);
        check((1..=MAX_DRAWINGS).contains(&n), "Flux drawing count")?;
        let rows = HEADER_SIZE + n as usize * ENTRY_SIZE;
        let extra = read_u32(data, 32) as usize;
        check(extra <= 32 * 1024 * 1024, "Flux shared field bounds")?;
        let mut end = rows + extra;
        check(data.len() >= end, "Truncated Flux directory")?;
        let mut crc = crc32fast::Hasher::new();
        crc.update(&data[..36]);
        crc.update(&[0; 4]);
        crc.update(&data[40..end]);
        check(
            crc.finalize() == read_u32(data, 36),
            "Flux directory checksum",
        )?;
        let options = Options {
            stride: read_u32(data, 8),
            fps_num: read_u32(data, 12),
            fps_den: read_u32(data, 16),
            width: read_u32(data, 20),
            height: read_u32(data, 24),
            group: read_u32(data, 28),
            ..Default::default()
        };
        validate_options(&options)?;
        let mut z = ZstdCodec::new()?;
        let prior = relief::read_prior(&options, &mut z, &data[rows..end])?;
        let mut toc: Vec<Entry> = Vec::with_capacity(n as usize);
        for i in 0..n {
            let row = &data[HEADER_SIZE + i as usize * ENTRY_SIZE..];
            let e = Entry {
                timing: Timing {
                    frame: read_u32(row, 0),
                    hold: read_u32(row, 4),
                    lens: core::array::from_fn(|j| f32::from_bits(read_u32(row, 48 + 4 * j))),
                },
                count: read_u32(row, 8),
                key: read_u32(row, 12),
                offset: u64::from_le_bytes(row[16..24].try_into().unwrap()),
                bytes: read_u32(row, 24),
                raw: read_u32(row, 28),
                crc: read_u32(row, 32),
                packet_crc: read_u32(row, 36),
                coding: read_u32(row, 44),
                ..Default::default()
            };
            validate_timing(&e.timing, toc.last())?;
            check(
                e.key == i
                    || (e.key < i && i - e.key < options.group && toc[e.key as usize].key == e.key),
                "Flux key dependency",
            )?;
            check(
                (1..=MAX_RECORDS).contains(&e.count)
                    && e.offset == end as u64
                    && e.raw == e.count * options.stride
                    && (1..=e.raw).contains(&e.bytes)
                    && read_u32(row, 40) == 0
                    && match e.coding {
                        RAW => e.bytes == e.raw,
                        ORDERED => true,
                        RELIEF => options.stride == 16,
                        WIDE | PATCH | VERTEX => options.stride == 32,
                        MOTION => options.stride == 32 && e.key < i,
                        SCAN => options.stride == 32 && i == e.key,
                        REPEAT => e.key < i && e.bytes == 1 && toc[e.key as usize].count == e.count,
                        RUNS => e.key < i,
                        _ => false,
                    },
                "Flux packet bounds",
            )?;
            end = end
                .checked_add(e.bytes as usize)
                .ok_or(Error::Invalid("Flux packet overflow"))?;
            toc.push(e);
        }
        check(end == data.len(), "Flux stream length")?;
        Ok(Self {
            data,
            options,
            toc: Arc::new(toc),
            z,
            prior: Arc::new(prior),
            surface: relief::Scratch::default(),
            cached: None,
            anchor: Vec::new(),
            out: Vec::new(),
        })
    }

    pub fn options(&self) -> &Options {
        &self.options
    }
    pub fn index(&self) -> &[Entry] {
        &self.toc
    }
    /// Return the drawing which covers the given tick, including holds.
    pub fn find(&self, tick: u32) -> Result<usize> {
        let pos = self.toc.partition_point(|e| e.timing.frame <= tick);
        check(
            pos > 0 && tick - self.toc[pos - 1].timing.frame < self.toc[pos - 1].timing.hold,
            "Outside timeline",
        )?;
        Ok(pos - 1)
    }

    /// Decode in painter order. A failed anchor read invalidates its cache entry.
    pub fn decode(&mut self, i: usize) -> Result<&[u8]> {
        let e = *self.toc.get(i).ok_or(Error::Invalid("Flux index"))?;
        let k = e.key as usize;
        if self.cached != Some(k) {
            self.cached = None;
            self.packet(k, false)?;
            core::mem::swap(&mut self.anchor, &mut self.out);
            self.cached = Some(k);
        }
        if k == i {
            return Ok(&self.anchor);
        }
        self.packet(i, true)?;
        Ok(&self.out)
    }

    fn packet(&mut self, i: usize, delta: bool) -> Result<()> {
        let e = self.toc[i];
        let n = e.count as usize;
        let start = e.offset as usize;
        let p = &self.data[start..start + e.bytes as usize];
        check(checksum(p) == e.packet_crc, "Flux packet checksum")?;
        let base = if delta { self.anchor.as_slice() } else { &[] };
        let z = &mut self.z;
        let out = &mut self.out;
        match e.coding {
            REPEAT => {
                check(p == [0], "Flux repeat")?;
                out.clear();
                out.extend_from_slice(base);
            }
            RUNS => reuse::decode(p, base, self.options.stride as usize, n, z, out)?,
            RAW => {
                out.clear();
                out.extend_from_slice(p)
            }
            ORDERED => {
                let size = z.frame_content_size(p)?;
                check(size == u64::from(e.raw) + 8, "Flux ordered size")?;
                let mut planes = vec![0; size as usize];
                z.decompress_exact(p, &mut planes)?;
                let reference = if read_u32(&planes, 4) == 0 {
                    &[][..]
                } else {
                    base
                };
                crate::ordered::undo_ordered(
                    &planes,
                    reference,
                    out,
                    self.options.stride as usize,
                )?;
            }
            WIDE => wide::decode(p, base, n, z, out)?,
            SCAN => scan::decode(p, n, z, out)?,
            RELIEF => self
                .surface
                .decode(p, n, &self.options, z, out, &self.prior)?,
            MOTION => motion::decode(p, base, n, z, out)?,
            VERTEX => vertex::decode(p, base, n, z, out)?,
            PATCH => patch::decode(p, base, n, z, out)?,
            _ => return Err(Error::Invalid("Flux coding")),
        }
        check(
            out.len() == e.raw as usize && checksum(out) == e.crc,
            "Flux reconstruction checksum",
        )
    }
}
