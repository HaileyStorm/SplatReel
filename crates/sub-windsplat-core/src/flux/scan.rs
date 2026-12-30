//! Independent wide scans. Some .splat writers sort by opacity times
//! ellipsoid volume. That hidden sort key constrains the third scale.
//! Use it only as a predictor and retain every IEEE bit in the residual.
use crate::{
    error::{check, Result},
    ordered::undo_ordered,
    FrameDecoder, FrameEncoder, ZstdCodec,
};
use alloc::{vec, vec::Vec};

const BLOCK: usize = 256;
const BAD: &str = "Invalid Flux scan";

#[inline]
fn scale(p: &[u8], at: usize) -> f64 {
    f64::from(f32::from_le_bytes(p[at..at + 4].try_into().unwrap()))
}

#[inline]
fn area(p: &[u8]) -> f64 {
    scale(p, 12) * scale(p, 16) * f64::from(p[27].max(1))
}

#[inline]
fn rotation(p: &[u8]) -> u8 {
    let norm = |b: u8| (i32::from(b) - 128).pow(2);
    let d = (16384 - norm(p[29]) - norm(p[30]) - norm(p[31])).max(0);
    (128 + (f64::from(d).sqrt() + 0.5) as u16) as u8
}

#[inline]
fn valid(x: f64) -> bool {
    (f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&x)
}

// Probes make this a cheap rejection for non-geometric or unsorted input.
// The reconstruction never relies on the accuracy of a probe.
pub(super) fn encode(src: &[u8], z: &mut ZstdCodec) -> Result<Vec<u8>> {
    let n = src.len() / 32;
    if n < 512 {
        return Ok(Vec::new());
    }
    let mut hits = 0;
    for i in 0..64 {
        let j = (n - 1) * i / 64;
        let a = &src[32 * j..];
        let b = &a[32..];
        let vol = |r: &[u8]| area(r) * scale(r, 20);
        let ratio = vol(a) / vol(b);
        if (0.75..1.33).contains(&ratio)
            && (a[28].wrapping_sub(rotation(a)) as i8).unsigned_abs() < 8
            && a[12..24] != b[12..24]
        {
            hits += 1
        }
    }
    if hits < 40 {
        return Ok(Vec::new());
    }
    let offset = 8 * n.div_ceil(BLOCK);
    let mut raw = vec![0; offset + 8 + src.len()];
    let (volumes, planes) = raw.split_at_mut(offset);
    for (block, rows) in src.chunks(32 * BLOCK).enumerate() {
        let mid = rows.len() / 64;
        let mut best = mid;
        for j in mid / 2..mid + mid / 2 {
            if rows[32 * j + 27] > rows[32 * best + 27] {
                best = j
            }
        }
        let pivot = &rows[32 * best..];
        let v = area(pivot) * scale(pivot, 20);
        volumes[block * 8..block * 8 + 8].copy_from_slice(&v.to_le_bytes());
        for (j, r) in rows.chunks_exact(32).enumerate() {
            if !valid(scale(r, 12)) || !valid(scale(r, 16)) || !valid(scale(r, 20)) {
                return Ok(Vec::new());
            }
            let pred = ((v / area(r)) as f32).to_bits();
            let sz = u32::from_le_bytes(r[20..24].try_into().unwrap());
            let mut t: [u8; 32] = r.try_into().unwrap();
            t[20..24].copy_from_slice(&sz.wrapping_sub(pred).to_le_bytes());
            t[24] = r[24].wrapping_sub(r[25]);
            t[26] = r[26].wrapping_sub(r[25]);
            t[28] = r[28].wrapping_sub(rotation(r));
            for (l, b) in t.into_iter().enumerate() {
                planes[8 + l * n + block * BLOCK + j] = b;
            }
        }
    }
    z.compress(&raw, 1)
}

pub(super) fn decode(src: &[u8], n: usize, z: &mut ZstdCodec, out: &mut Vec<u8>) -> Result<()> {
    let offset = 8 * n.div_ceil(BLOCK);
    let mut raw = vec![0; offset + 8 + 32 * n];
    z.decompress_exact(src, &mut raw)?;
    let (volumes, planes) = raw.split_at(offset);
    check(planes[..8] == [0u8; 8], BAD)?;
    undo_ordered(planes, &[], out, 32)?;
    for (rows, bytes) in out.chunks_mut(32 * BLOCK).zip(volumes.chunks_exact(8)) {
        let v = f64::from_le_bytes(bytes.try_into().unwrap());
        check(v.is_finite() && v > 0., BAD)?;
        for p in rows.chunks_exact_mut(32) {
            check(valid(scale(p, 12)) && valid(scale(p, 16)), BAD)?;
            let pred = ((v / area(p)) as f32).to_bits();
            let dz = u32::from_le_bytes(p[20..24].try_into().unwrap());
            p[20..24].copy_from_slice(&pred.wrapping_add(dz).to_le_bytes());
            p[24] = p[24].wrapping_add(p[25]);
            p[26] = p[26].wrapping_add(p[25]);
            p[28] = p[28].wrapping_add(rotation(p));
        }
    }
    Ok(())
}
