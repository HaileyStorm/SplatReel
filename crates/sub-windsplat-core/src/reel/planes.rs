//! A bounded search for the original ordered byte-plane representation.
//! Score contiguous strips, not a strided subsample: short repetitions and
//! transitions are part of the signal. Only the selected transform touches
//! every record. The masks are explicit; sampling cannot change any bits.
use crate::{wire::set_u32, FrameEncoder, Result, ZstdCodec};
use alloc::{vec, vec::Vec};

pub(super) fn encode(
    src: &[u8],
    base: &[u8],
    w: usize,
    z: &mut ZstdCodec,
) -> Result<(Vec<u8>, bool)> {
    let n = src.len() / w;
    if n < 4096 {
        let packet = crate::ordered::encode_ordered(src, base, w, z, 1)?;
        if !packet.is_empty() {
            return Ok((packet, !base.is_empty()));
        }
        return Ok((crate::ordered::encode_ordered(src, &[], w, z, 1)?, false));
    }
    let block = 512;
    let strips = 8;
    let mut samples = vec![[0u8; 4]; block * strips];
    let mut lane = vec![0; block * strips];
    let mut pred = 0u32;
    let mut time = 0u32;
    for k in 0..w {
        for (s, part) in samples.chunks_exact_mut(block).enumerate() {
            let first = s * (n - block) / (strips - 1);
            let mut prev = 0u8;
            let mut diff = 0u8;
            for (j, slot) in part.iter_mut().enumerate() {
                let i = (first + j) * w + k;
                let value = src[i];
                let delta = value.wrapping_sub(base.get(i).copied().unwrap_or(0));
                *slot = [
                    value,
                    value.wrapping_sub(prev),
                    delta,
                    delta.wrapping_sub(diff),
                ];
                prev = value;
                diff = delta;
            }
        }
        let mut best = usize::MAX;
        let mut mode = 0;
        for m in 0..if base.is_empty() { 2 } else { 4 } {
            for (out, s) in lane.iter_mut().zip(&samples) {
                *out = s[m]
            }
            let cost = z.price(&lane, 1)?;
            if cost < best {
                best = cost;
                mode = m
            }
        }
        pred |= ((mode & 1) as u32) << k;
        time |= ((mode >> 1) as u32) << k;
    }
    encode_masked(src, base, w, z, pred, time)
}

pub(super) fn encode_masked(
    src: &[u8],
    base: &[u8],
    w: usize,
    z: &mut ZstdCodec,
    pred: u32,
    time: u32,
) -> Result<(Vec<u8>, bool)> {
    let n = src.len() / w;
    let mut raw = vec![0; 8 + src.len()];
    set_u32(&mut raw, 0, pred);
    set_u32(&mut raw, 4, time);
    // Difference records before the transpose. Fixed-size lanes let the
    // compiler perform both predictions with byte-vector subtracts.
    let mask = |p: u32, first: usize| -> [u8; 16] {
        core::array::from_fn(|k| 0u8.wrapping_sub(((p >> (first + k)) & 1) as u8))
    };
    for first in (0..w).step_by(16) {
        let spatial = mask(pred, first);
        let temporal = mask(time, first);
        let mut carry = [0; 16];
        for block in (0..n).step_by(16) {
            let count = (n - block).min(16);
            let mut rows = [[0; 16]; 16];
            for (i, row) in rows[..count].iter_mut().enumerate() {
                let at = (block + i) * w + first;
                let a = src[at..].first_chunk::<16>().unwrap();
                let b = base
                    .get(at..)
                    .and_then(|s| s.first_chunk::<16>())
                    .unwrap_or(&[0; 16]);
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                crate::ordered::delta16(a, b, &spatial, &temporal, &mut carry, row);
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                for k in 0..16 {
                    let x = a[k].wrapping_sub(b[k] & temporal[k]);
                    row[k] = x.wrapping_sub(carry[k]);
                    carry[k] = x & spatial[k];
                }
            }
            let columns = crate::ordered::transpose_tile(&rows);
            for (k, col) in columns.iter().enumerate() {
                let start = 8 + (first + k) * n + block;
                if count == 16 {
                    raw[start..start + 16].copy_from_slice(col);
                } else {
                    raw[start..start + count].copy_from_slice(&col[..count]);
                }
            }
        }
    }
    Ok((z.compress(&raw, 1)?, time != 0))
}

// Price a small sample of the four byte predictors with integer bit lengths.
// This profile favors low planning cost over running a Zstd trial per lane.
// The selected masks are explicit, so a poor estimate cannot alter records.
pub(super) fn masks(src: &[u8], base: &[u8], w: usize) -> (u32, u32) {
    let n = src.len() / w;
    let mut scores = [[0u32; 4]; 32];
    let samples = n.min(128);
    let zero = [0; 32];
    for index in 0..samples {
        let i = index * n / samples;
        let at = i * w;
        let row = &src[at..at + w];
        let prev = if i == 0 { &zero[..w] } else { &src[at - w..at] };
        let key = base.get(at..at + w).unwrap_or(&zero[..w]);
        let last = at
            .checked_sub(w)
            .and_then(|j| base.get(j..at))
            .unwrap_or(&zero[..w]);
        for k in 0..w {
            let a = row[k];
            let b = a.wrapping_sub(prev[k]);
            let c = a.wrapping_sub(key[k]);
            let d = c.wrapping_sub(prev[k].wrapping_sub(last[k]));
            for (score, s) in scores[k].iter_mut().zip([a, b, c, d]) {
                *score += 8 - (s as i8).unsigned_abs().leading_zeros();
            }
        }
    }
    let mut pred = 0;
    let mut time = 0;
    for (k, s) in scores[..w].iter().enumerate() {
        let mode = (0..if base.is_empty() { 2 } else { 4 })
            .min_by_key(|&i| s[i])
            .unwrap();
        pred |= ((mode & 1) as u32) << k;
        time |= ((mode >> 1) as u32) << k;
    }
    (pred, time)
}
