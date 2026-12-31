//! Invert a camera-space fit back to the half-pixel cell it came from.
//! The fitted floats are authoritative. The forward pass rejects a prediction
//! unless the inverse expression reconstructs every position and scale bit.
//! No camera, cell layout or quantization is imposed on other drawings.
use super::{fit, relief};
use crate::{
    error::{check, Error, Result},
    wire::read_u32,
    FrameDecoder, FrameEncoder, Options, ZstdCodec,
};
use alloc::{vec, vec::Vec};

const AXES: [u8; 4] = [255, 128, 128, 128];
const TRITS: [u8; 5] = [1, 3, 9, 27, 81];
const DELTA: [f32; 3] = [0., -1., 1.];
// Four address planes, two depth planes, four color planes. Floating
// depth needs two more planes for the exponent and exact rounding digits.
const MM: usize = 10;
const GRID: usize = 12;
const BAD: &str = "Invalid projected SplatReel cell";
const EVEN: [u32; 16] = [0, 1, 4, 5, 16, 17, 20, 21, 64, 65, 68, 69, 80, 81, 84, 85];

// The low byte is Morton order within an 8x8 tile. Tiles themselves
// use raster order, leaving nine bits each for the tile row and column.
fn address(x: u32, y: u32) -> u32 {
    ((y >> 4) << 17) | ((x >> 4) << 8) | EVEN[(x & 15) as usize] | (EVEN[(y & 15) as usize] << 1)
}

fn position(index: u32) -> (u32, u32) {
    let compact = |mut v: u32| {
        v &= 0x55;
        v = (v | (v >> 1)) & 0x33;
        (v | (v >> 2)) & 15
    };
    (
        (index >> 4 & 0x1ff0) | compact(index),
        (index >> 13 & 0x1ff0) | compact(index >> 1),
    )
}

fn predict([fx, fy, cx, cy]: [f32; 4], x: u32, y: u32, z: u16) -> [f32; 5] {
    // Cell centers at half-pixel resolution have their size in the low bit.
    // Scales have 32 times the resolution of positions (0.55 * 32 = 17.6).
    let side = 1u32 << (x | 8).trailing_zeros();
    let units = f32::from(z);
    let radius = 17.6 * side as f32 * units;
    [
        (x as f32 * 0.5 - cx) * units / fx,
        (y as f32 * 0.5 - cy) * units / fy,
        radius / fx,
        radius / fy,
        radius * 0.4 / fx,
    ]
    .map(f32::round)
}

pub(super) fn encode(src: &[u8], lens: [f32; 4], z: &mut ZstdCodec) -> Result<Vec<u8>> {
    let n = src.len() / 32;
    let [fx, fy, _, _] = lens;
    if n < 64 || fx <= 0. || fy <= 0. || src[28..32] != AXES {
        return Ok(Vec::new());
    }
    // The common scene fit can recover an integer optical depth. Verify
    // every geometry word, including signed zeros, before omitting corrections.
    // A mismatched record restarts the lossless grid predictor from scratch.
    let mut raw = vec![0; GRID * n];
    if planes::<true>(src, lens, &mut raw) {
        z.compress(&raw[..MM * n], 1)
    } else if planes::<false>(src, lens, &mut raw) {
        z.compress(&raw, 1)
    } else {
        Ok(Vec::new())
    }
}

fn planes<const MILLIMETRES: bool>(src: &[u8], lens: [f32; 4], raw: &mut [u8]) -> bool {
    let n = src.len() / 32;
    let [fx, fy, cx, cy] = lens;
    let mut prev = [0u32; 6];
    let inv = 0.125 / fx.max(fy).max(1.);
    for (i, b) in src.chunks_exact(32).enumerate() {
        let f = |at| f32::from_bits(read_u32(b, at));
        let depth = f(8);
        if b[28..] != AXES || !(depth > 0. && depth.is_finite()) {
            return false;
        }
        let x = (2. * (fx * f(0) / depth + cx)).round() as u32;
        let y = (2. * (fy * f(4) / depth + cy)).round() as u32;
        if x >= 8192 || y >= 8192 {
            return false;
        }
        let (power, q, code) = if MILLIMETRES {
            let mm = (depth * 1000.).round() as u16;
            let Ok(values) = fit::projection(x, y, f32::from(mm) / 1000., lens) else {
                return false;
            };
            if values
                .iter()
                .enumerate()
                .any(|(j, v)| v.to_bits() != read_u32(b, 4 * j))
            {
                return false;
            }
            (0, mm, 0)
        } else {
            let power = (depth * inv).to_bits() >> 23;
            if !(40..=200).contains(&power) {
                return false;
            }
            // The stored depth may have rounded across the fitted grid's
            // power-of-two boundary. Use whichever step reconstructs exactly.
            let corrections = |power: u32| {
                if !(40..=200).contains(&power) {
                    return None;
                }
                let unit = f32::from_bits(power << 23);
                let q = (depth / unit) as u16;
                if f32::from(q) * unit != depth {
                    return None;
                }
                let pred = predict(lens, x, y, q);
                let mut code = 0;
                for (j, offset) in [0, 4, 12, 16, 20].into_iter().enumerate() {
                    let step = if j < 2 { unit } else { unit / 32. };
                    let target = f(offset);
                    let k = match target / step - pred[j] {
                        0. => 0,
                        -1. => 1,
                        1. => 2,
                        _ => return None,
                    };
                    if ((pred[j] + DELTA[k]) * step).to_bits() != target.to_bits() {
                        return None;
                    }
                    code += TRITS[j] * k as u8;
                }
                Some((power, q, code))
            };
            let Some((power, q, code)) = corrections(power)
                .or_else(|| corrections(power - 1))
                .or_else(|| corrections(power + 1))
            else {
                return false;
            };
            (power, q, code)
        };
        let [r, g, blue, a] = b[24..28].try_into().unwrap();
        let words = [
            address(x, y),
            u32::from(q),
            u32::from(g),
            u32::from(r.wrapping_sub(g)),
            u32::from(blue.wrapping_sub(g)),
            u32::from(a),
        ];
        let diff: [u32; 6] = core::array::from_fn(|j| words[j].wrapping_sub(prev[j]));
        prev = words;
        for (j, v) in diff[0].to_le_bytes().into_iter().enumerate() {
            raw[j * n + i] = v;
        }
        let d = diff[1] as u16;
        let d = if MILLIMETRES {
            (d << 1) ^ ((d as i16 >> 15) as u16)
        } else {
            d
        };
        raw[4 * n + i] = d as u8;
        raw[5 * n + i] = (d >> 8) as u8;
        let color = if MILLIMETRES {
            6
        } else {
            raw[6 * n + i] = power as u8;
            raw[7 * n + i] = code;
            8
        };
        for j in 0..4 {
            raw[(color + j) * n + i] = diff[2 + j] as u8;
        }
    }
    true
}

// In both layouts, address and color are deltas in painter order.
#[derive(Default)]
struct Cells {
    index: u32,
    color: [u8; 4],
}

impl Cells {
    #[inline]
    fn next(&mut self, raw: &[u8], n: usize, i: usize) -> Result<(u32, u32, [u8; 4])> {
        self.index = self
            .index
            .wrapping_add(u32::from_le_bytes(core::array::from_fn(|j| raw[j * n + i])));
        check(self.index < 1 << 26, BAD)?;
        let (x, y) = position(self.index);
        let offset = raw.len() - 4 * n;
        for (j, c) in self.color.iter_mut().enumerate() {
            *c = c.wrapping_add(raw[offset + j * n + i]);
        }
        let [g, r, b, a] = self.color;
        Ok((x, y, [r.wrapping_add(g), g, b.wrapping_add(g), a]))
    }
}

struct Depth<'a> {
    raw: &'a [u8],
    n: usize,
    lens: [f32; 4],
    q: u16,
}

impl Depth<'_> {
    #[inline]
    fn write(&mut self, i: usize, x: u32, y: u32, b: &mut [u8]) -> Result<()> {
        let n = self.n;
        let d = u16::from_le_bytes([self.raw[i], self.raw[n + i]]);
        let floats = if self.raw.len() == 2 * n {
            self.q = self.q.wrapping_add((d >> 1) ^ 0u16.wrapping_sub(d & 1));
            fit::projection(x, y, f32::from(self.q) / 1000., self.lens)?
        } else {
            self.q = self.q.wrapping_add(d);
            let power = self.raw[2 * n + i];
            let code = self.raw[3 * n + i];
            check(self.q > 0 && (40..=200).contains(&power) && code < 243, BAD)?;
            let unit = f32::from_bits(u32::from(power) << 23);
            let pred = predict(self.lens, x, y, self.q);
            let value = |j: usize| {
                (pred[j] + DELTA[((code / TRITS[j]) % 3) as usize])
                    * if j < 2 { unit } else { unit / 32. }
            };
            [
                value(0),
                value(1),
                f32::from(self.q) * unit,
                value(2),
                value(3),
                value(4),
            ]
        };
        for (chunk, v) in b.chunks_exact_mut(4).zip(floats) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        b[28..].copy_from_slice(&AXES);
        Ok(())
    }
}

pub(super) fn decode(
    p: &[u8],
    n: usize,
    lens: [f32; 4],
    z: &mut ZstdCodec,
    out: &mut Vec<u8>,
) -> Result<()> {
    let len = z.frame_content_size(p)?;
    check(
        lens[0] > 0. && lens[1] > 0. && (len == (n * MM) as u64 || len == (n * GRID) as u64),
        BAD,
    )?;
    let raw = z.inflate(p, len as usize)?;
    let mut d = Depth {
        raw: &raw[4 * n..raw.len() - 4 * n],
        n,
        lens,
        q: 0,
    };
    let mut cells = Cells::default();
    out.resize(32 * n, 0);
    for (i, b) in out.chunks_exact_mut(32).enumerate() {
        let (x, y, rgba) = cells.next(raw, n, i)?;
        d.write(i, x, y, b)?;
        b[24..28].copy_from_slice(&rgba);
    }
    Ok(())
}

// Reuse the tile grammar and context-coded pigment predictor. A constant
// registered depth leaves the cell order unchanged. The camera depths
// themselves stay in a separate stream, one per original record.
pub(super) fn tile(p: &[u8], n: usize, o: &Options, z: &mut ZstdCodec) -> Result<Vec<u8>> {
    let len = z.frame_content_size(p)? as usize;
    let raw = z.inflate(p, len)?;
    let mut surface = vec![0; 16 * n];
    let mut cells = Cells::default();
    for (i, b) in surface.chunks_exact_mut(16).enumerate() {
        let (x, y, rgba) = cells.next(raw, n, i)?;
        let side = 1u8 << (x | 8).trailing_zeros();
        b[..2].copy_from_slice(&((x * 8) as u16).to_le_bytes());
        b[2..4].copy_from_slice(&((y * 8) as u16).to_le_bytes());
        b[4..12].copy_from_slice(&[0, 128, 128, 128, 20 * side, 19 * side, 128, 5]);
        b[12..].copy_from_slice(&rgba);
    }
    let depth = raw[4 * n..len - 4 * n].to_vec();
    let surface = relief::encode(&surface, o, z, &[])?;
    if surface.is_empty() {
        return Ok(Vec::new());
    }
    let header = z.compress(&depth, 7)?;
    let mut packet = Vec::with_capacity(4 + header.len() + surface.len());
    packet.extend_from_slice(&(header.len() as u32).to_le_bytes());
    packet.extend_from_slice(&header);
    packet.extend_from_slice(&surface);
    Ok(packet)
}

pub(super) fn decode_tiled(
    p: &[u8],
    n: usize,
    lens: [f32; 4],
    o: &Options,
    z: &mut ZstdCodec,
    scratch: &mut relief::Scratch,
    out: &mut Vec<u8>,
) -> Result<()> {
    check(p.len() > 4 && lens[0] > 0. && lens[1] > 0., BAD)?;
    let (header, surface) = p[4..]
        .split_at_checked(read_u32(p, 0) as usize)
        .ok_or(Error::Invalid(BAD))?;
    let len = z.frame_content_size(header)?;
    check(len == (2 * n) as u64 || len == (4 * n) as u64, BAD)?;
    let cells = scratch.cells(surface, n, o, z)?;
    let mut d = Depth {
        raw: z.inflate(header, len as usize)?,
        n,
        lens,
        q: 0,
    };
    out.resize(32 * n, 0);
    for (i, (p, b)) in cells.iter().zip(out.chunks_exact_mut(32)).enumerate() {
        check(p.z == 32768, BAD)?;
        d.write(i, u32::from(p.x >> 3), u32::from(p.y >> 3), b)?;
        b[24..28].copy_from_slice(&[p.r, p.g, p.b, p.a]);
    }
    Ok(())
}
