//! Surfaces with two equal radii and nearly proportional thickness.
//! A learned multiplier predicts the third scale; keep signed ULP corrections.
//! No quantization. If any correction does not fit, use a different packet.
//!
//! The first 8*n bytes are a literal interleaved stream of the two low
//! bytes of X, Y, Z, radius. The rest is one Zstd frame: an f64 multiplier,
//! then 32 byte planes in record order. XYZ/radius high bytes and all
//! material bytes are anchor-relative. Column 20 carries a signed thickness
//! correction. Zero padding in the other columns compresses cheaply and
//! lets the ordered SIMD kernel do the entire transpose and anchor add.
use crate::ordered::undo_ordered;
use crate::{
    error::{check, Result},
    FrameDecoder, FrameEncoder, ZstdCodec,
};
use alloc::{vec, vec::Vec};

const BAD: &str = "Invalid proportional scale packet";
const W: usize = 32;

fn value(row: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(row[i..i + 4].try_into().unwrap())
}
fn positive(x: f32) -> bool {
    x >= f32::MIN_POSITIVE && x.is_finite()
}
pub(super) fn encode(src: &[u8], base: &[u8], z: &mut ZstdCodec) -> Result<Vec<u8>> {
    let n = src.len() / W;
    if n < 128 || (!base.is_empty() && base.len() != src.len()) {
        return Ok(Vec::new());
    }
    // Robust ratio estimate; every point is checked again below.
    let mut samples = [0f64; 17];
    let mut varies = false;
    let mut literal_changes = 0;
    for (j, s) in samples.iter_mut().enumerate() {
        let r = &src[(j * (n - 1) / 16) * W..];
        let a = value(r, 12);
        let b = value(r, 20);
        if r[12..16] != r[16..20] || !positive(a) || !positive(b) {
            return Ok(Vec::new());
        }
        varies |= r[12..16] != src[12..16];
        // A literal mantissa stream wastes space on quantized positions
        // and largely unchanged anchors. Leave these to the other models.
        let offset = (j * (n - 1) / 16) * W;
        let reference = if base.is_empty() {
            src
        } else {
            &base[offset..]
        };
        for k in [0, 4, 8, 12] {
            literal_changes += usize::from(r[k..k + 2] != reference[k..k + 2]);
        }
        *s = f64::from(b) / f64::from(a);
    }
    if !varies || literal_changes < 34 {
        return Ok(Vec::new());
    }
    samples.sort_unstable_by(f64::total_cmp);
    let ratio = samples[8];
    if samples[16] - samples[0] > ratio * 0.0001 {
        return Ok(Vec::new());
    }
    let mut raw = vec![0; 8 + W * n];
    raw[..8].copy_from_slice(&ratio.to_le_bytes());
    let p = &mut raw[8..];
    // Keeping the noisy mantissa bits out of the entropy model improves
    // coding of the more predictable high bytes as well as throughput.
    let mut body = vec![0; 8 * n];
    for (i, (r, v)) in src
        .chunks_exact(W)
        .zip(body.chunks_exact_mut(8))
        .enumerate()
    {
        let b = if base.is_empty() {
            &[0; W][..]
        } else {
            &base[i * W..]
        };
        let radius = value(r, 12);
        let thick = value(r, 20);
        if r[12..16] != r[16..20] || !positive(radius) || !positive(thick) {
            return Ok(Vec::new());
        }
        let pred = (f64::from(radius) * ratio) as f32;
        if !positive(pred) {
            return Ok(Vec::new());
        }
        let d = thick.to_bits().wrapping_sub(pred.to_bits()) as i32;
        let Ok(c) = i8::try_from(d) else {
            return Ok(Vec::new());
        };
        p[20 * n + i] = c as u8;
        for j in 0..4 {
            v[2 * j..2 * j + 2].copy_from_slice(&r[4 * j..4 * j + 2]);
            p[(4 * j + 2) * n + i] = r[4 * j + 2].wrapping_sub(b[4 * j + 2]);
            p[(4 * j + 3) * n + i] = r[4 * j + 3].wrapping_sub(b[4 * j + 3]);
        }
        for j in 24..32 {
            p[j * n + i] = r[j].wrapping_sub(b[j])
        }
    }
    body.extend_from_slice(&z.compress(&raw, 1)?);
    Ok(body)
}

pub(super) fn decode(
    packet: &[u8],
    base: &[u8],
    n: usize,
    z: &mut ZstdCodec,
    out: &mut Vec<u8>,
) -> Result<()> {
    check(base.is_empty() || base.len() == n * W, BAD)?;
    let (body, packet) = packet
        .split_at_checked(n * 8)
        .ok_or(crate::Error::Invalid(BAD))?;
    check(z.frame_content_size(packet)? == (8 + n * W) as u64, BAD)?;
    let mut raw = vec![0; 8 + n * W];
    z.decompress_exact(packet, &mut raw)?;
    let ratio = f64::from_le_bytes(raw[..8].try_into().unwrap());
    check(ratio > 0.0 && ratio.is_finite(), BAD)?;
    // The multiplier is already consumed. Reuse its eight bytes for
    // the two masks expected by the ordered inverse.
    let mask = if base.is_empty() { 0u32 } else { 0xff00_cccc };
    raw[..4].fill(0);
    raw[4..8].copy_from_slice(&mask.to_le_bytes());
    undo_ordered(&raw, base, out, W)?;
    for (r, v) in out.chunks_exact_mut(W).zip(body.chunks_exact(8)) {
        for j in 0..4 {
            r[4 * j..4 * j + 2].copy_from_slice(&v[2 * j..2 * j + 2]);
        }
        r.copy_within(12..16, 16);
        let radius = value(r, 12);
        check(positive(radius), BAD)?;
        let pred = (f64::from(radius) * ratio) as f32;
        check(positive(pred), BAD)?;
        let x = pred.to_bits().wrapping_add_signed(i32::from(r[20] as i8));
        r[20..24].copy_from_slice(&x.to_le_bytes());
    }
    Ok(())
}
