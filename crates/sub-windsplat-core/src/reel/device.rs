//! Host side of the opt-in GPU ordered profile. The device transforms the
//! records, the host owns framing, Zstd, reference selection and integrity.
//! CUDA and WebGPU share this code, including arbitrary seek windows.
//!
//! A job has eight little-endian u32 words: byte offset, record count,
//! key byte offset, key count, spatial mask, temporal mask, record stride
//! and mode (0: ordered, 1: already reconstructed). Each byte lane is
//! differenced against the key first, then its previous value. Missing key
//! bytes and the first previous value are zero. The planar representation
//! is tightly packed even when a lane ends in the middle of a word.
//! Offsets within the input and output match. A batch has no dependencies
//! on earlier dispatches. Inverse callers must verify before consuming it.
use super::{checked_packet, finish, plan, Decoder, ORDERED, RAW, REPEAT};
use crate::{
    checksum,
    error::{check, Error, Result},
    wire::{read_u32, validate_options, validate_timing},
    Drawing, Entry, FrameDecoder, FrameEncoder, Options, ZstdCodec, ENTRY_SIZE, HEADER_SIZE,
    MAX_DRAWINGS,
};
use alloc::{vec, vec::Vec};
use core::ops::Range;

// Enough for one maximum-sized drawing and its key. Bound the number of
// jobs independently so metadata stays small on tiny sprite sequences.
pub(super) const MAX_BYTES: usize = 64 << 20;
pub(super) const MAX_JOBS: usize = 4096;
const INVALID: Error = Error::Invalid("Invalid SplatReel device batch");

impl Decoder<'_> {
    /// Is there any ordered work in this range for a device to accelerate?
    pub fn has_ordered(&self, range: Range<usize>) -> Result<bool> {
        Ok(self
            .index()
            .get(range)
            .ok_or(INVALID)?
            .iter()
            .any(|e| e.coding == ORDERED))
    }
}

/// A validated, bounded set of record transforms for one dispatch.
pub struct Batch<B = Vec<u8>> {
    options: Options,
    rows: Vec<Entry>,
    jobs: Vec<[u32; 8]>,
    input: B,
    end: usize,
    prefix: usize,
    inverse: bool,
}

/// Assemble a clip directly from ordered device results. Reserves one
/// directory and appends each batch once, without copying, checksumming or
/// parsing a second set of standalone files. Append batches in drawing order.
pub struct Writer {
    options: Options,
    count: usize,
    toc: Vec<Entry>,
    data: Vec<u8>,
}

impl Writer {
    pub fn new(options: &Options, count: usize) -> Result<Self> {
        validate_options(options)?;
        check(
            (1..=MAX_DRAWINGS as usize).contains(&count),
            "SplatReel drawing count",
        )?;
        Ok(Self {
            options: options.clone(),
            count,
            toc: Vec::with_capacity(count),
            data: vec![0; HEADER_SIZE + ENTRY_SIZE * count],
        })
    }

    /// Add the transformed planes for the next batch. The next row is
    /// always independent at a device batch boundary.
    pub fn append<B: AsRef<[u8]> + AsMut<[u8]> + Sync>(
        &mut self,
        batch: &Batch<B>,
        planes: &[u8],
    ) -> Result<()> {
        check(
            !batch.inverse
                && batch.options == self.options
                && batch.end <= self.count
                && batch.end == self.toc.len() + batch.rows.len(),
            "SplatReel device batch order",
        )?;
        validate_timing(&batch.rows[0].timing, self.toc.last())?;
        let prev = self.data.len();
        match batch.pack_into(planes, &mut self.data) {
            Ok(mut rows) => {
                let base = self.toc.len() as u32;
                for e in &mut rows {
                    e.key += base;
                }
                self.toc.extend(rows);
                Ok(())
            }
            Err(e) => {
                self.data.truncate(prev);
                Err(e)
            }
        }
    }

    pub fn finish(mut self) -> Result<Vec<u8>> {
        check(
            self.toc.len() == self.count,
            "Incomplete SplatReel device batches",
        )?;
        finish(&self.options, &self.toc, 0, &mut self.data);
        Ok(self.data)
    }
}

impl Batch {
    /// Prepare the next chunk of a clip. At a chunk boundary the first
    /// drawing is independent, just as at a cut. Join the resulting streams
    /// with [super::join] if more than one batch was needed.
    pub fn encode(o: &Options, drawings: &[Drawing], first: usize) -> Result<Self> {
        Self::encode_in(o, drawings, first, |len| Ok(vec![0; len]))
    }

    /// Prepare the longest bounded prefix of a nonempty request. Include
    /// earlier keys only when required, without decoding intervening rows.
    /// Non-ordered packets use the ordinary checked CPU decoder.
    pub fn decode(d: &mut Decoder<'_>, request: Range<usize>) -> Result<Self> {
        Self::decode_in(d, request, |len| Ok(vec![0; len]))
    }
}

#[cfg(feature = "rayon")]
use rayon::prelude::*;

impl<B: AsRef<[u8]> + AsMut<[u8]> + Sync> Batch<B> {
    /// As [Batch::encode], writing into caller-supplied staging memory.
    pub fn encode_in(
        o: &Options,
        drawings: &[Drawing],
        first: usize,
        allocate: impl FnOnce(usize) -> Result<B>,
    ) -> Result<Self> {
        check(
            drawings.len() <= MAX_DRAWINGS as usize,
            "SplatReel drawing count",
        )?;
        let tail = drawings.get(first..).ok_or(INVALID)?;
        let mut bytes = 0;
        let count = tail
            .iter()
            .take(MAX_JOBS)
            .take_while(|d| {
                if d.records.len() > MAX_BYTES - bytes {
                    return false;
                }
                bytes += d.records.len();
                true
            })
            .count();
        let part = &tail[..count];
        let mut rows = plan(o, part, false)?;
        let mut input = allocate(bytes)?;
        check(input.as_mut().len() == bytes, "SplatReel staging size")?;
        let mut jobs: Vec<[u32; 8]> = Vec::with_capacity(count);
        let mut remaining = input.as_mut();
        let mut tasks = Vec::with_capacity(count);
        for (i, (d, e)) in part.iter().zip(&rows).enumerate() {
            let key = e.key as usize;
            let (offset, n, base) = if key == i {
                (0, 0, &[][..])
            } else {
                (jobs[key][0], jobs[key][1], part[key].records.as_slice())
            };
            jobs.push([
                (bytes - remaining.len()) as u32,
                e.count,
                offset,
                n,
                0,
                0,
                o.stride,
                0,
            ]);
            let (dst, tail) = remaining.split_at_mut(e.raw as usize);
            tasks.push((dst, d.records.as_slice(), base));
            remaining = tail;
        }
        #[cfg(feature = "rayon")]
        let work = tasks.into_par_iter().zip(&mut jobs).zip(&mut rows);
        #[cfg(not(feature = "rayon"))]
        let work = tasks.into_iter().zip(&mut jobs).zip(&mut rows);
        work.enumerate()
            .for_each(|(i, (((dst, src, base), job), e))| {
                dst.copy_from_slice(src);
                e.crc = checksum(src);
                if src == base {
                    job[5] = 1;
                    e.coding = REPEAT;
                } else {
                    (job[4], job[5]) = super::planes::masks(src, base, o.stride as usize);
                }
                if job[5] == 0 {
                    job[2] = 0;
                    job[3] = 0;
                    e.key = i as u32;
                }
            });
        Ok(Self {
            options: o.clone(),
            rows,
            jobs,
            input,
            end: first + count,
            prefix: 0,
            inverse: false,
        })
    }

    /// As [Batch::decode], using a reusable staging buffer.
    pub fn decode_in(
        d: &mut Decoder<'_>,
        request: Range<usize>,
        allocate: impl FnOnce(usize) -> Result<B>,
    ) -> Result<Self> {
        let rows = d.index().get(request.clone()).ok_or(INVALID)?;
        check(!rows.is_empty(), "Empty SplatReel device request")?;
        let mut keys = Vec::new();
        let mut bytes = 0;
        let mut count = 0;
        for e in rows {
            let key = e.key as usize;
            let external = key < request.start && !keys.contains(&key);
            let added = e.raw as usize + if external { d.toc[key].raw as usize } else { 0 };
            if count + keys.len() + usize::from(external) >= MAX_JOBS || added > MAX_BYTES - bytes {
                break;
            }
            if external {
                keys.push(key);
            }
            count += 1;
            bytes += added;
        }
        let end = request.start + count;
        let prefix = keys.len();
        let mut input = allocate(bytes)?;
        check(input.as_mut().len() == bytes, "SplatReel staging size")?;
        let mut jobs: Vec<[u32; 8]> = Vec::with_capacity(prefix + count);
        let mut rows = Vec::with_capacity(prefix + count);
        let w = d.options.stride;
        let mut remaining = input.as_mut();
        let mut targets = Vec::with_capacity(prefix + count);
        for i in keys.iter().copied().chain(request.start..end) {
            let e = d.toc[i];
            let offset = (bytes - remaining.len()) as u32;
            let (dst, tail) = remaining.split_at_mut(e.raw as usize);
            remaining = tail;
            let mut job = [offset, e.count, 0, 0, 0, 0, w, 0];
            if e.coding != ORDERED {
                dst.copy_from_slice(d.decode(i)?);
                job[7] = 1;
            } else if (e.key as usize) != i {
                let key = e.key as usize;
                let k = if key < request.start {
                    keys.iter().position(|&j| j == key).ok_or(INVALID)?
                } else {
                    prefix + key - request.start
                };
                job[2] = jobs[k][0];
                job[3] = jobs[k][1];
            }
            rows.push(e);
            jobs.push(job);
            targets.push(dst);
        }
        let data = d.data.as_ref();
        let inflate =
            |z: &mut ZstdCodec, e: &Entry, job: &mut [u32; 8], dst: &mut [u8]| -> Result<()> {
                if job[7] != 0 {
                    return Ok(());
                }
                let packet = checked_packet(data, e)?;
                let size = e.raw as usize + 8;
                check(
                    z.frame_content_size(packet)? == size as u64,
                    "SplatReel ordered size",
                )?;
                let tmp = z.inflate(packet, size)?;
                let pred = read_u32(tmp, 0);
                let time = read_u32(tmp, 4);
                check(
                    (w == 32 || (pred | time) >> 16 == 0) && (time == 0 || job[3] != 0),
                    "Invalid ordered mode",
                )?;
                if time == 0 {
                    job[2] = 0;
                    job[3] = 0;
                }
                job[4] = pred;
                job[5] = time;
                dst.copy_from_slice(&tmp[8..]);
                Ok(())
            };
        #[cfg(feature = "rayon")]
        targets
            .into_par_iter()
            .zip(&mut jobs)
            .zip(&rows)
            .try_for_each_init(ZstdCodec::new, |z, ((dst, job), e)| {
                inflate(z.as_mut().map_err(|e| e.clone())?, e, job, dst)
            })?;
        #[cfg(not(feature = "rayon"))]
        {
            for ((dst, job), e) in targets.into_iter().zip(&mut jobs).zip(&rows) {
                inflate(&mut d.z, e, job, dst)?;
            }
        }
        Ok(Self {
            options: d.options.clone(),
            rows,
            jobs,
            input,
            end,
            prefix,
            inverse: true,
        })
    }

    /// Exclusive next drawing number, excluding extra dependencies.
    pub fn end(&self) -> usize {
        self.end
    }

    /// Contiguous, aligned GPU buffer, shared by all jobs in the batch.
    pub fn input(&self) -> &[u8] {
        self.input.as_ref()
    }

    /// See the [module documentation](self) for the device layout.
    pub fn jobs(&self) -> &[[u32; 8]] {
        &self.jobs
    }

    /// True when reconstructing row-major records from planes.
    pub fn inverse(&self) -> bool {
        self.inverse
    }

    /// Compress GPU-produced planes. CRCs are computed from the original
    /// records, so a damaged device result cannot pass playback silently.
    pub fn pack(&self, planes: &[u8]) -> Result<Vec<u8>> {
        let mut data = vec![0; HEADER_SIZE + self.rows.len() * ENTRY_SIZE];
        let toc = self.pack_into(planes, &mut data)?;
        finish(&self.options, &toc, 0, &mut data);
        Ok(data)
    }

    fn pack_into(&self, planes: &[u8], data: &mut Vec<u8>) -> Result<Vec<Entry>> {
        check(
            !self.inverse && planes.len() == self.input().len(),
            "SplatReel device plane size",
        )?;
        let mut toc = self.rows.clone();
        let pack = |i: usize, mut e: Entry, z: &mut ZstdCodec| -> Result<_> {
            let [offset, _, _, _, pred, time, _, _] = self.jobs[i];
            let start = offset as usize;
            let end = start + e.raw as usize;
            let src = &self.input()[start..end];
            let mut packet = if e.coding == REPEAT {
                vec![0]
            } else {
                e.coding = ORDERED;
                let mut buf = Vec::with_capacity(src.len() + 8);
                buf.extend_from_slice(&pred.to_le_bytes());
                buf.extend_from_slice(&time.to_le_bytes());
                buf.extend_from_slice(&planes[start..end]);
                z.compress(&buf, 1)?
            };
            if packet.len() >= src.len() {
                e.coding = RAW;
                e.key = i as u32;
                packet = src.to_vec();
            }
            e.bytes = packet.len() as u32;
            e.packet_crc = checksum(&packet);
            Ok((e, packet))
        };
        #[cfg(feature = "rayon")]
        super::batch::pack_parallel(&mut toc, data, pack)?;
        #[cfg(not(feature = "rayon"))]
        {
            let mut z = ZstdCodec::new()?;
            for (i, e) in toc.iter_mut().enumerate() {
                let (row, packet) = pack(i, *e, &mut z)?;
                *e = row;
                e.offset = data.len() as u64;
                data.extend_from_slice(&packet);
            }
        }
        Ok(toc)
    }

    /// Validate every reconstructed drawing, including any earlier key.
    /// Returns the byte offset of the first requested drawing.
    pub fn verify(&self, output: &[u8]) -> Result<usize> {
        check(
            self.inverse && output.len() == self.input().len(),
            "SplatReel device output size",
        )?;
        #[cfg(feature = "rayon")]
        let pairs = self.rows.par_iter().zip(&self.jobs);
        #[cfg(not(feature = "rayon"))]
        let mut pairs = self.rows.iter().zip(&self.jobs);
        pairs.try_for_each(|(e, job)| {
            let offset = job[0] as usize;
            check(
                checksum(&output[offset..offset + e.raw as usize]) == e.crc,
                "SplatReel reconstruction checksum",
            )
        })?;
        Ok(self.jobs[self.prefix][0] as usize)
    }

    /// Validate a decoded batch before delivering any of the requested rows.
    pub fn visit(
        &self,
        output: &[u8],
        mut visit: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        self.verify(output)?;
        let first = self.end - (self.rows.len() - self.prefix);
        for (i, job) in self.jobs[self.prefix..].iter().enumerate() {
            let start = job[0] as usize;
            visit(
                first + i,
                &output[start..start + (job[1] * job[6]) as usize],
            )?;
        }
        Ok(())
    }
}

fn shift_table(p: usize, row: &mut [u32]) {
    use crc32fast::Hasher;
    let zeros = Hasher::new_with_initial_len(0, 1 << p);
    for (i, block) in row.chunks_exact_mut(256).enumerate() {
        for bit in 0..8 {
            let mut unit = Hasher::new_with_initial(1 << (i * 8 + bit));
            unit.combine(&zeros);
            let value = unit.finalize();
            for j in 0..1 << bit {
                block[j + (1 << bit)] = block[j] ^ value;
            }
        }
    }
}

// Whole tiles always span 4096, 8192 or 16384 bytes. Fold their CRCs
// with the same byte tables as the shaders. Only the final partial tile
// of each drawing needs the general variable-length combine operation.
static TILE_SHIFT: std::sync::LazyLock<[[u32; 1024]; 3]> = std::sync::LazyLock::new(|| {
    let mut tables = [[0; 1024]; 3];
    for (i, row) in tables.iter_mut().enumerate() {
        shift_table(i + 12, row);
    }
    tables
});

/// Tables for the parallel CRC-32 check on a device-resident decode. Table
/// p shifts a CRC across 2^p bytes. The four byte contributions XOR together.
/// Use the same polynomial and combination rule as the ordinary reader.
pub fn crc_tables() -> Vec<u32> {
    let mut tables = vec![0; 14 * 1024];
    for (p, row) in tables.chunks_exact_mut(1024).enumerate() {
        shift_table(p, row);
    }
    tables
}

impl<B: AsRef<[u8]> + AsMut<[u8]> + Sync> Batch<B> {
    /// Check one IEEE CRC per consecutive device tile. Tiles start over at
    /// each drawing. The last tile contributes its real, unpadded length.
    /// Check all dependencies as well as the requested range before the
    /// renderer gets access to the buffer.
    pub fn verify_tiles(&self, sums: &[u32], tile_records: usize) -> Result<usize> {
        use crc32fast::Hasher;
        check(
            self.inverse && matches!(tile_records, 256 | 512),
            "Invalid SplatReel CRC tiling",
        )?;
        let tile_bytes = tile_records * self.options.stride as usize;
        let table = &TILE_SHIFT[tile_bytes.trailing_zeros() as usize - 12];
        let mut iter = sums.iter();
        for row in &self.rows {
            let mut crc = 0u32;
            let mut remaining = row.raw as usize;
            while remaining >= tile_bytes {
                let [a, b, c, d] = crc.to_le_bytes();
                crc = table[a as usize]
                    ^ table[256 + b as usize]
                    ^ table[512 + c as usize]
                    ^ table[768 + d as usize]
                    ^ *iter.next().ok_or(INVALID)?;
                remaining -= tile_bytes;
            }
            if remaining > 0 {
                let sum = *iter.next().ok_or(INVALID)?;
                let mut partial = Hasher::new_with_initial(crc);
                partial.combine(&Hasher::new_with_initial_len(sum, remaining as u64));
                crc = partial.finalize();
            }
            check(crc == row.crc, "SplatReel reconstruction checksum")?;
        }
        check(iter.next().is_none(), "Excess SplatReel tile CRCs")?;
        Ok(self.jobs[self.prefix][0] as usize)
    }
}
