//! SplatReel lossless, slice-backed animation codec.
//! The directory has the WSP row layout but a distinct magic and packet grammar.
//! All coordinates, attributes and IEEE-754 payload bits survive unchanged.
use crate::error::{check, Error, Result};
use crate::wire::{build_directory, read_u32, set_u32, validate_options, validate_timing};
use crate::{
    checksum, Drawing, Entry, FrameDecoder, Options, Timing, ZstdCodec, ENTRY_SIZE, HEADER_SIZE,
    MAX_DRAWINGS, MAX_RECORDS,
};
use alloc::{borrow::Cow, sync::Arc, vec, vec::Vec};

#[cfg(feature = "rayon")]
mod batch;
#[cfg(feature = "rayon")]
pub use batch::visit_wsp_parallel;
pub mod device;
mod entropy;
mod fit;
mod trials;
pub use fit::{fit_portrait, fit_rgba, fit_scene, FitGuides};
mod join;
pub use join::join;
mod motion;
mod patch;
mod planes;
mod projected;
mod regions;
mod relief;
mod reuse;
mod scan;
#[cfg(test)]
mod tests;
mod vertex;
mod wide;

/// File signature for the indexed SplatReel stream.
pub const MAGIC: &[u8; 4] = b"SRL1";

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
const REGIONS: u32 = 10;
const PROJECTED: u32 = 11;
const TILED: u32 = 12;

/// Pack fitted drawings without changing the bytes or order. Every source cut
/// begins an independent group; individual packets may also be independent.
pub fn encode(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, false, Profile::Adaptive)
}

/// Learn the compressed shared field once, before distributing whole groups
/// to independent encoders (e.g. Web Workers). An empty result means no field.
pub fn learn_field(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    plan(o, drawings, false)?;
    let mut field = Vec::new();
    relief::learn(o, drawings, &mut ZstdCodec::new()?, &mut field)?;
    Ok(field)
}

/// Encode a standalone clip or contiguous groups using a previously learned
/// field. The first drawing is always a key. An empty field disables learning.
pub fn encode_with_field(o: &Options, drawings: &[Drawing], field: &[u8]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, false, Profile::Shared(field))
}

/// Compress bounded batches concurrently, then write packets in drawing order.
/// There are no dependencies on earlier compressed outputs.
#[cfg(feature = "rayon")]
pub fn encode_parallel(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, true, Profile::Adaptive)
}

/// Write the GPU-friendly ordered profile on a CPU. This skips geometry
/// models and Zstd filter trials and usually produces a larger file.
pub fn encode_ordered(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, false, Profile::Ordered)
}

/// Like [encode_ordered], using the current Rayon pool.
#[cfg(feature = "rayon")]
pub fn encode_ordered_parallel(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, true, Profile::Ordered)
}

/// Optional extra compression trials for portrait/video fits and coherent
/// point tracks. Retains the adaptive packet whenever the extra work
/// fails to save bytes.
pub fn encode_human(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, false, Profile::Human(None))
}

/// As [encode_human], with an externally learned shared field.
pub fn encode_human_with_field(o: &Options, drawings: &[Drawing], field: &[u8]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, false, Profile::Human(Some(field)))
}

/// As [encode_human], using the current Rayon pool.
#[cfg(feature = "rayon")]
pub fn encode_human_parallel(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, true, Profile::Human(None))
}

/// Try both adaptive and ordered predictions for every drawing, including
/// the optional human trials and splits at changes in record structure.
/// Compare complete files when a shared field or device batch boundaries
/// affect the choice. Favors size over encoding time.
pub fn encode_best(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    best(o, drawings, false)
}

#[cfg(feature = "rayon")]
/// As [encode_best], using the current Rayon pool.
pub fn encode_best_parallel(o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
    best(o, drawings, true)
}

/// A worker's part of [encode_best]. Keep exactly this field in the part.
/// Compare field costs only once all groups have been assembled.
pub fn encode_best_with_field(o: &Options, drawings: &[Drawing], field: &[u8]) -> Result<Vec<u8>> {
    encode_impl(o, drawings, false, Profile::Best(Some(field)))
}

fn best(o: &Options, drawings: &[Drawing], parallel: bool) -> Result<Vec<u8>> {
    let mut file = encode_impl(o, drawings, parallel, Profile::Best(None))?;
    // A field has a fixed cost. Compare complete streams, not the sum of
    // apparent per-packet savings. No field means no second prediction pass.
    if read_u32(&file, 32) != 0 {
        let plain = encode_impl(o, drawings, parallel, Profile::Best(Some(&[])))?;
        if plain.len() < file.len() {
            file = plain;
        }
    }
    // A device batch may introduce extra keys. Deltas from that plan
    // cannot be spliced blindly into another stream. Compare the entire
    // ordered encoding if the planned key indices actually change.
    if key_indices(o, drawings, false).ne(key_indices(o, drawings, true)) {
        let ordered = encode_impl(o, drawings, parallel, Profile::Ordered)?;
        if ordered.len() < file.len() {
            file = ordered;
        }
    }
    Ok(file)
}

#[derive(Clone, Copy)]
enum Profile<'a> {
    Adaptive,
    Shared(&'a [u8]),
    Ordered,
    Human(Option<&'a [u8]>),
    Best(Option<&'a [u8]>),
}

// Iterate without allocating a second directory when comparing the two
// key schedules. Use the device writers' exact byte and job limits.
fn key_indices<'a>(
    o: &Options,
    drawings: &'a [Drawing],
    ordered: bool,
) -> impl Iterator<Item = u32> + 'a {
    let group = o.group as usize;
    let mut key = 0;
    let (mut first, mut bytes) = (0, 0);
    drawings.iter().enumerate().map(move |(i, d)| {
        if ordered {
            let len = d.records.len();
            if i - first == device::MAX_JOBS || len > device::MAX_BYTES - bytes {
                first = i;
                key = i;
                bytes = 0;
            }
            bytes += len;
        }
        if d.cut || i - key >= group {
            key = i
        }
        key as u32
    })
}

fn plan(o: &Options, drawings: &[Drawing], ordered: bool) -> Result<Vec<Entry>> {
    validate_options(o)?;
    check(
        !drawings.is_empty() && drawings.len() <= MAX_DRAWINGS as usize,
        "SplatReel drawing count",
    )?;
    let mut toc = Vec::with_capacity(drawings.len());
    let w = o.stride as usize;
    for (d, key) in drawings.iter().zip(key_indices(o, drawings, ordered)) {
        validate_timing(&d.timing, toc.last())?;
        let len = d.records.len();
        check(
            len > 0 && len.is_multiple_of(w) && len / w <= MAX_RECORDS as usize,
            "SplatReel record count",
        )?;
        toc.push(Entry {
            timing: d.timing,
            count: (len / w) as u32,
            key,
            raw: len as u32,
            ..Entry::default()
        });
    }
    Ok(toc)
}

fn encode_impl(
    o: &Options,
    drawings: &[Drawing],
    parallel: bool,
    profile: Profile<'_>,
) -> Result<Vec<u8>> {
    let ordered = matches!(profile, Profile::Ordered);
    let best = matches!(profile, Profile::Best(..));
    let mut toc = plan(o, drawings, ordered)?;
    let size = HEADER_SIZE + toc.len() * ENTRY_SIZE;
    let mut data = vec![0; size];
    let mut z = ZstdCodec::new()?;
    let prior = if let Profile::Shared(field)
    | Profile::Human(Some(field))
    | Profile::Best(Some(field)) = profile
    {
        check(
            field.len() <= 32 * 1024 * 1024,
            "SplatReel shared field bounds",
        )?;
        let prior = relief::read_prior(o, &mut z, field)?;
        data.extend_from_slice(field);
        prior
    } else if ordered {
        Vec::new()
    } else {
        relief::learn(o, drawings, &mut z, &mut data)?
    };
    let extra = data.len() - size;
    let pack = |i: usize, mut e: Entry, z: &mut ZstdCodec| -> Result<_> {
        let base = if i == e.key as usize {
            &[][..]
        } else {
            drawings[e.key as usize].records.as_slice()
        };
        let src = &drawings[i].records;
        let width = o.stride as usize;
        let (coding, packet, depends) = if ordered {
            ordered_packet(src, base, width, z)?
        } else {
            let pick = compress(src, base, o, z, &prior, e.timing.lens)?;
            if best {
                let whole = trials::improve(src, base, o, z, pick, true)?;
                regions::improve(src, base, o, z, &prior, whole, e.timing.lens)?
            } else if matches!(profile, Profile::Human(_)) {
                trials::improve(src, base, o, z, pick, false)?
            } else {
                pick
            }
        };
        if !depends {
            e.key = i as u32
        }
        e.coding = coding;
        e.bytes = packet.len() as u32;
        e.crc = checksum(src);
        e.packet_crc = checksum(&packet);
        Ok((e, packet))
    };
    #[cfg(feature = "rayon")]
    if parallel && toc.len() > 1 && rayon::current_num_threads() > 1 {
        batch::pack_parallel(&mut toc, &mut data, pack)?;
        finish(o, &toc, extra, &mut data);
        return Ok(data);
    }
    #[cfg(not(feature = "rayon"))]
    let _ = parallel;
    for (i, e) in toc.iter_mut().enumerate() {
        let (entry, packet) = pack(i, *e, &mut z)?;
        *e = entry;
        e.offset = data.len() as u64;
        data.extend_from_slice(&packet);
    }
    finish(o, &toc, extra, &mut data);
    Ok(data)
}

fn finish(o: &Options, toc: &[Entry], extra: usize, data: &mut [u8]) {
    let mut header = build_directory(o, toc, false, false, false);
    let size = header.len();
    header[..4].copy_from_slice(MAGIC);
    set_u32(&mut header, 36, 0);
    set_u32(&mut header, 32, extra as u32);
    let mut c = crc32fast::Hasher::new();
    c.update(&header);
    c.update(&data[size..size + extra]);
    let crc = c.finalize();
    set_u32(&mut header, 36, crc);
    data[..size].copy_from_slice(&header);
}

fn ordered_packet(
    src: &[u8],
    base: &[u8],
    width: usize,
    z: &mut ZstdCodec,
) -> Result<(u32, Vec<u8>, bool)> {
    if src == base {
        return Ok((REPEAT, vec![0], true));
    }
    let (pred, time) = planes::masks(src, base, width);
    let (packet, depends) = planes::encode_masked(src, base, width, z, pred, time)?;
    if packet.len() >= src.len() {
        Ok((RAW, src.to_vec(), false))
    } else {
        Ok((ORDERED, packet, depends))
    }
}

fn compress(
    src: &[u8],
    base: &[u8],
    o: &Options,
    z: &mut ZstdCodec,
    prior: &[[u8; 4]],
    lens: [f32; 4],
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
    if w == 32 {
        let cells = projected::encode(src, lens, z)?;
        if !cells.is_empty() {
            if !runs.is_empty() && runs.len() < cells.len() {
                return Ok((RUNS, runs, true));
            }
            return Ok((PROJECTED, cells, false));
        }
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
        // A float affine predictor can introduce fractional mantissas into
        // an otherwise quantized animation. If all three coordinates share
        // a zero low byte across a sample, keep the byte-aligned deltas.
        let grid = packet.is_empty()
            && src.len() == base.len()
            && src.len() >= 64 * 32
            && (0..64).all(|i| {
                let p = i * (src.len() / 32) / 64 * 32;
                (src[p] | src[p + 4] | src[p + 8] | base[p] | base[p + 4] | base[p + 8]) == 0
            });
        if grid {
            coding = ORDERED;
            let (pred, time) = planes::masks(src, base, w);
            (packet, depends) = planes::encode_masked(src, base, w, z, pred, time)?;
        } else {
            let candidate = motion::encode::<false>(src, base, z)?;
            if !candidate.is_empty() && (packet.is_empty() || candidate.len() < packet.len()) {
                coding = MOTION;
                packet = candidate;
                depends = true;
            }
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
    data: Cow<'a, [u8]>,
    options: Options,
    toc: Arc<Vec<Entry>>,
    z: ZstdCodec,
    cached: Option<usize>,
    prior: Arc<Vec<[u8; 4]>>,
    surface: relief::Scratch,
    anchor: Vec<u8>,
    out: Vec<u8>,
}
impl Decoder<'static> {
    /// Take ownership of the input, keeping the directory and seek cache alive
    /// without a second copy or a self-referential wrapper.
    pub fn from_vec(data: Vec<u8>) -> Result<Self> {
        Self::open(Cow::Owned(data), None)
    }
}
impl<'a> Decoder<'a> {
    /// Validate the complete directory before allocating any drawing buffers.
    pub fn new(data: &'a [u8]) -> Result<Self> {
        Self::open(Cow::Borrowed(data), None)
    }

    fn open(source: Cow<'a, [u8]>, shared: Option<&Decoder<'_>>) -> Result<Self> {
        let data = source.as_ref();
        check(
            data.len() >= HEADER_SIZE && data.starts_with(MAGIC),
            "SplatReel header",
        )?;
        let n = read_u32(data, 4);
        check((1..=MAX_DRAWINGS).contains(&n), "SplatReel drawing count")?;
        let rows = HEADER_SIZE + n as usize * ENTRY_SIZE;
        let extra = read_u32(data, 32) as usize;
        check(extra <= 32 * 1024 * 1024, "SplatReel shared field bounds")?;
        let mut end = rows + extra;
        check(data.len() >= end, "Truncated SplatReel directory")?;
        let mut crc = crc32fast::Hasher::new();
        crc.update(&data[..36]);
        crc.update(&[0; 4]);
        crc.update(&data[40..end]);
        check(
            crc.finalize() == read_u32(data, 36),
            "SplatReel directory checksum",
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
        let prior = if let Some(first) = shared {
            // Joining chunks validates every directory, but only needs to
            // inflate a byte-identical field for the same grid once.
            let start = HEADER_SIZE + first.toc.len() * ENTRY_SIZE;
            let stop = first.toc[0].offset as usize;
            check(
                options == first.options && data[rows..end] == first.data[start..stop],
                "Incompatible SplatReel parts",
            )?;
            Arc::clone(&first.prior)
        } else {
            Arc::new(relief::read_prior(&options, &mut z, &data[rows..end])?)
        };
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
                "SplatReel key dependency",
            )?;
            check(
                (1..=MAX_RECORDS).contains(&e.count)
                    && e.offset == end as u64
                    && e.raw == e.count * options.stride
                    && (1..=e.raw).contains(&e.bytes)
                    && read_u32(row, 40) == 0
                    && (e.coding == REGIONS
                        || valid_kind(
                            e.coding,
                            options.stride,
                            e.bytes,
                            e.raw,
                            if e.key < i {
                                toc[e.key as usize].raw
                            } else {
                                0
                            },
                        )),
                "SplatReel packet bounds",
            )?;
            end = end
                .checked_add(e.bytes as usize)
                .ok_or(Error::Invalid("SplatReel packet overflow"))?;
            toc.push(e);
        }
        check(end == data.len(), "SplatReel stream length")?;
        Ok(Self {
            data: source,
            options,
            toc: Arc::new(toc),
            z,
            prior,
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
        let e = *self.toc.get(i).ok_or(Error::Invalid("SplatReel index"))?;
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
        if e.coding == REPEAT {
            // The immutable cached anchor has already passed its raw CRC.
            check(checked_packet(&self.data, &e)? == [0], "SplatReel repeat")?;
            check(
                e.crc == self.toc[k].crc,
                "SplatReel reconstruction checksum",
            )?;
            return Ok(&self.anchor);
        }
        self.packet(i, true)?;
        Ok(&self.out)
    }

    fn packet(&mut self, i: usize, delta: bool) -> Result<()> {
        let e = self.toc[i];
        let n = e.count as usize;
        let p = checked_packet(&self.data, &e)?;
        let base = if delta { self.anchor.as_slice() } else { &[] };
        let out = &mut self.out;
        if e.coding == RAW {
            // The raw bytes are the exact packet we just checked.
            check(e.crc == e.packet_crc, "SplatReel reconstruction checksum")?;
            out.clear();
            out.extend_from_slice(p);
            return Ok(());
        }
        let mut decoder = Inverse {
            lens: e.timing.lens,
            options: &self.options,
            z: &mut self.z,
            surface: &mut self.surface,
            prior: &self.prior,
        };
        if e.coding == REGIONS {
            regions::decode(&mut decoder, p, base, n, out)?;
        } else {
            decoder.expand(e.coding, p, base, n, out)?;
        }
        check(
            out.len() == e.raw as usize && checksum(out) == e.crc,
            "SplatReel reconstruction checksum",
        )
    }
}

// Shared by directory validation and the non-recursive region parser.
fn valid_kind(code: u32, stride: u32, len: u32, raw: u32, base: u32) -> bool {
    match code {
        RAW => len == raw,
        ORDERED => true,
        RELIEF => stride == 16,
        WIDE | PATCH | VERTEX => stride == 32,
        MOTION => stride == 32 && base != 0,
        SCAN | PROJECTED | TILED => stride == 32 && base == 0,
        REPEAT => base == raw && len == 1,
        RUNS => base != 0,
        _ => false,
    }
}

struct Inverse<'a> {
    lens: [f32; 4],
    options: &'a Options,
    z: &'a mut ZstdCodec,
    surface: &'a mut relief::Scratch,
    prior: &'a [[u8; 4]],
}

impl Inverse<'_> {
    fn expand(
        &mut self,
        code: u32,
        p: &[u8],
        base: &[u8],
        n: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let stride = self.options.stride as usize;
        let z = &mut *self.z;
        match code {
            RAW => {
                out.clear();
                out.extend_from_slice(p);
            }
            REPEAT => {
                check(p == [0], "SplatReel repeat")?;
                out.clear();
                out.extend_from_slice(base);
            }
            RUNS => reuse::decode(p, base, stride, n, z, out)?,
            ORDERED => {
                let size = z.frame_content_size(p)?;
                check(size == (n * stride) as u64 + 8, "SplatReel ordered size")?;
                let planes = z.inflate(p, size as usize)?;
                let reference = if read_u32(planes, 4) == 0 {
                    &[][..]
                } else {
                    base
                };
                crate::ordered::undo_ordered(planes, reference, out, stride)?;
            }
            WIDE => wide::decode(p, base, n, z, out)?,
            SCAN => scan::decode(p, n, z, out)?,
            RELIEF => self
                .surface
                .decode(p, n, self.options, z, out, self.prior)?,
            MOTION => motion::decode(p, base, n, z, out)?,
            VERTEX => vertex::decode(p, base, n, z, out)?,
            PROJECTED => projected::decode(p, n, self.lens, z, out)?,
            TILED => projected::decode_tiled(p, n, self.lens, self.options, z, self.surface, out)?,
            PATCH => patch::decode(p, base, n, z, out)?,
            _ => return Err(Error::Invalid("SplatReel coding")),
        }
        Ok(())
    }
}

// The directory has already established bounds and contiguous offsets.
fn checked_packet<'a>(data: &'a [u8], e: &Entry) -> Result<&'a [u8]> {
    let start = e.offset as usize;
    let p = &data[start..start + e.bytes as usize];
    check(checksum(p) == e.packet_crc, "SplatReel packet checksum")?;
    Ok(p)
}
