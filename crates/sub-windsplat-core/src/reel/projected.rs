//! Invert a camera-space fit back to the half-pixel cell it came from.
//! The fitted floats are authoritative. The forward pass rejects a prediction
//! unless the inverse expression reconstructs every position and scale bit.
//! No camera, cell layout or quantization is imposed on other drawings.
use crate::{
    error::{check, Result},
    wire::read_u32,
    FrameDecoder, FrameEncoder, ZstdCodec,
};
use alloc::{vec, vec::Vec};

const AXES: [u8; 4] = [255, 128, 128, 128];
const TRITS: [u8; 5] = [1, 3, 9, 27, 81];
const DELTA: [f32; 3] = [0., -1., 1.];
const LANES: usize = 12;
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
    let [fx, fy, cx, cy] = lens;
    if n < 64 || fx <= 0. || fy <= 0. || src[28..32] != AXES {
        return Ok(Vec::new());
    }
    let mut raw = vec![0; LANES * n];
    let mut prev = [0u32; 6];
    let inv = 0.125 / fx.max(fy).max(1.);
    for (i, b) in src.chunks_exact(32).enumerate() {
        let f = |at| f32::from_bits(read_u32(b, at));
        let depth = f(8);
        if b[28..] != AXES || !(depth > 0. && depth.is_finite()) {
            return Ok(Vec::new());
        }
        let x = (2. * (fx * f(0) / depth + cx)).round() as u32;
        let y = (2. * (fy * f(4) / depth + cy)).round() as u32;
        if x >= 8192 || y >= 8192 {
            return Ok(Vec::new());
        }
        let power = (depth * inv).to_bits() >> 23;
        if !(40..=200).contains(&power) {
            return Ok(Vec::new());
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
            return Ok(Vec::new());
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
        let [l0, l1, l2, l3] = diff[0].to_le_bytes();
        let lanes = [
            l0,
            l1,
            l2,
            l3,
            diff[1] as u8,
            (diff[1] >> 8) as u8,
            power as u8,
            code,
            diff[2] as u8,
            diff[3] as u8,
            diff[4] as u8,
            diff[5] as u8,
        ];
        for (j, v) in lanes.into_iter().enumerate() {
            raw[j * n + i] = v;
        }
    }
    z.compress(&raw, 1)
}

pub(super) fn decode(
    p: &[u8],
    n: usize,
    lens: [f32; 4],
    z: &mut ZstdCodec,
    out: &mut Vec<u8>,
) -> Result<()> {
    check(
        lens[0] > 0. && lens[1] > 0. && z.frame_content_size(p)? == (LANES * n) as u64,
        BAD,
    )?;
    let raw = z.inflate(p, LANES * n)?;
    out.resize(32 * n, 0);
    let (mut index, mut q) = (0u32, 0u16);
    let mut color = [0u8; 4];
    for (i, b) in out.chunks_exact_mut(32).enumerate() {
        let byte = |lane: usize| raw[lane * n + i];
        index = index.wrapping_add(u32::from_le_bytes([byte(0), byte(1), byte(2), byte(3)]));
        q = q.wrapping_add(u16::from_le_bytes([byte(4), byte(5)]));
        let power = byte(6);
        let code = byte(7);
        check(
            index < 1 << 26 && q > 0 && (40..=200).contains(&power) && code < 243,
            BAD,
        )?;
        let unit = f32::from_bits(u32::from(power) << 23);
        let (x, y) = position(index);
        let pred = predict(lens, x, y, q);
        let value = |j: usize| {
            (pred[j] + DELTA[((code / TRITS[j]) % 3) as usize])
                * if j < 2 { unit } else { unit / 32. }
        };
        let floats = [
            value(0),
            value(1),
            f32::from(q) * unit,
            value(2),
            value(3),
            value(4),
        ];
        for (chunk, v) in b.chunks_exact_mut(4).zip(floats) {
            chunk.copy_from_slice(&v.to_le_bytes());
        }
        for (j, c) in color.iter_mut().enumerate() {
            *c = c.wrapping_add(byte(8 + j));
        }
        let [g, dr, db, a] = color;
        b[24..28].copy_from_slice(&[dr.wrapping_add(g), g, db.wrapping_add(g), a]);
        b[28..].copy_from_slice(&AXES);
    }
    Ok(())
}
