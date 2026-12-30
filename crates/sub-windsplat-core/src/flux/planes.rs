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
    let mut raw = vec![0; 8 + src.len()];
    set_u32(&mut raw, 0, pred);
    set_u32(&mut raw, 4, time);
    let mut last = [0u8; 32];
    for (b, rows) in src.chunks(512 * w).enumerate() {
        let first = b * 512;
        for (k, carry) in last[..w].iter_mut().enumerate() {
            let plane = 8 + k * n + first;
            let dst = &mut raw[plane..plane + rows.len() / w];
            if time >> k & 1 == 0 {
                for (v, row) in dst.iter_mut().zip(rows.chunks_exact(w)) {
                    *v = row[k]
                }
            } else {
                for (i, (v, row)) in dst.iter_mut().zip(rows.chunks_exact(w)).enumerate() {
                    *v = row[k].wrapping_sub(base.get((first + i) * w + k).copied().unwrap_or(0))
                }
            }
            if pred >> k & 1 != 0 {
                for v in dst {
                    let cur = *v;
                    *v = cur.wrapping_sub(*carry);
                    *carry = cur;
                }
            }
        }
    }
    Ok((z.compress(&raw, 1)?, time != 0))
}
