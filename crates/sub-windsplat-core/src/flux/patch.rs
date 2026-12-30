//! Empirical interpolation of repeated surface patches, with no template.
//! Each XYZ coordinate contributes an independent sample row. A greedy
//! pivot adds a basis function shared by all axes and all patches. Only
//! the weights and the values at the pivots are needed to predict a patch.
//!
//! One Zstd frame. Four little-endian u32 fields (period, leading record
//! count, rank, material mode), then f32 weights in position-major order,
//! pivot XYZ triples per patch, 12 zigzag correction planes and materials.
//! Material modes: 0 raw tails, 1 identical to anchor, 2 one tail per
//! complete patch. Prefix and suffix records use zero XYZ prediction.
use crate::error::{check, Result};
use crate::{FrameDecoder, FrameEncoder, ZstdCodec};
use alloc::vec;
use alloc::vec::Vec;

const MAX: usize = 512;
const RANK: usize = 8;
const BAD: &str = "Invalid patch payload";
fn word(s: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(s[i..i + 4].try_into().unwrap())
}
fn scalar(s: &[u8], i: usize) -> f64 {
    f64::from(f32::from_bits(word(s, i)))
}

// Vote using complete runs only. Alignment can begin inside a patch.
fn discover(src: &[u8]) -> Option<(usize, usize)> {
    let n = (src.len() / 32).min(8192);
    let runs = |visit: &mut dyn FnMut(usize, usize)| {
        for (a, b) in [(12, 32), (12, 24), (24, 28), (28, 32), (27, 28)] {
            let mut start = 0;
            for i in 1..n {
                let p = i * 32;
                if src[p + a..p + b] != src[p + a - 32..p + b - 32] {
                    if start != 0 {
                        visit(start, i - start)
                    }
                    start = i;
                }
            }
        }
    };
    let mut votes = [0usize; MAX + 1];
    runs(&mut |_, len| {
        if len <= MAX {
            votes[len] += 1
        }
    });
    let l = (8..=MAX).max_by_key(|&i| votes[i] * i)?;
    if n / l < 8 || votes[l] * l < n / 3 {
        return None;
    }
    votes.fill(0);
    runs(&mut |i, len| {
        if len == l {
            votes[i % l] += 1
        }
    });
    let offset = (0..l).max_by_key(|&i| votes[i])?;
    (votes[offset] * l >= n / 3).then_some((l, offset))
}

type Weights = [f64; RANK];
fn learn(data: &[u8], l: usize, m: usize) -> Option<(Vec<Weights>, Vec<usize>)> {
    let sample = m.min(32);
    let mut rows = vec![0.; sample * 3 * l];
    for (i, row) in rows.chunks_exact_mut(l).enumerate() {
        let p = i / 3 * m / sample * l * 32 + (i % 3) * 4;
        let mut scale = 0f64;
        for (j, x) in row.iter_mut().enumerate() {
            *x = scalar(data, p + j * 32);
            if !x.is_finite() {
                return None;
            }
            scale = scale.max(x.abs());
        }
        let first = row[0];
        if scale > 0. {
            for x in row {
                *x = (*x - first) / scale;
            }
        }
    }
    let mut weights = vec![[0.; RANK]; l];
    for w in &mut weights {
        w[0] = 1.;
    }
    let mut pivots = vec![0];
    loop {
        let idx = (0..rows.len()).fold(0, |best, i| {
            if rows[i].abs() > rows[best].abs() {
                i
            } else {
                best
            }
        });
        if rows[idx].abs() < 0.00004 {
            return (pivots.len() > 1).then_some((weights, pivots));
        }
        let r = pivots.len();
        // Keep at least half the rows predictive. The encoder separately
        // charges actual pivot and model bits against a direct predictor.
        if r >= RANK || r >= l / 2 {
            return None;
        }
        let col = idx % l;
        pivots.push(col);
        let basis: Vec<_> = rows[idx - col..idx - col + l]
            .iter()
            .map(|x| x / rows[idx])
            .collect();
        // Rank-one elimination updates both the residual matrix and
        // the interpolant. Old pivots remain exact in real arithmetic.
        let old = weights[col];
        for (w, &b) in weights.iter_mut().zip(&basis) {
            for k in 0..r {
                w[k] -= old[k] * b
            }
            w[r] = b;
        }
        for row in rows.chunks_exact_mut(l) {
            let a = row[col];
            for (x, &b) in row.iter_mut().zip(&basis) {
                *x -= a * b;
            }
        }
    }
}

#[inline(always)]
fn predict(weights: &[f64], samples: &[[f64; 3]]) -> [u32; 3] {
    let mut q = [0.; 3];
    for (&w, x) in weights.iter().zip(samples) {
        q[0] += w * x[0];
        q[1] += w * x[1];
        q[2] += w * x[2];
    }
    q.map(|v| (v as f32).to_bits())
}

pub(super) fn encode(src: &[u8], base: &[u8], z: &mut ZstdCodec) -> Result<(Vec<u8>, bool)> {
    let n = src.len() / 32;
    if !(64..=crate::MAX_RECORDS as usize).contains(&n) || n * 32 != src.len() {
        return Ok((Vec::new(), false));
    }
    let Some((l, offset)) = discover(src) else {
        return Ok((Vec::new(), false));
    };
    let m = (n - offset) / l;
    let Some((mut weights, pivots)) = learn(&src[32 * offset..], l, m) else {
        return Ok((Vec::new(), false));
    };
    let r = pivots.len();
    let reuse = base.len() == src.len()
        && src
            .chunks_exact(32)
            .zip(base.chunks_exact(32))
            .all(|(x, y)| x[12..] == y[12..]);
    let uniform = !reuse
        && src[offset * 32..]
            .chunks_exact(l * 32)
            .all(|group| group.chunks_exact(32).all(|row| row[12..] == group[12..32]));
    let mode = match (reuse, uniform) {
        (true, _) => 1,
        (_, true) => 2,
        _ => 0,
    };
    let mut buf = Vec::with_capacity(16 + l * r * 4 + m * r * 12 + n * 12);
    for v in [l, offset, r, mode] {
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    for w in &mut weights {
        for x in &mut w[..r] {
            *x = f64::from(*x as f32);
            buf.extend_from_slice(&(*x as f32).to_le_bytes());
        }
    }
    let pos = buf.len() + m * r * 12;
    let mut planes = vec![0u8; n * 12];
    let mut bits = 0usize;
    let mut control = 0usize;
    let mut samples = [[0.; 3]; RANK];
    for (i, row) in src.chunks_exact(32).enumerate() {
        let pred = if (offset..offset + m * l).contains(&i) {
            let j = (i - offset) % l;
            if j == 0 {
                for (q, &pivot) in samples.iter_mut().zip(&pivots) {
                    let k = (i + pivot) * 32;
                    *q = core::array::from_fn(|a| scalar(src, k + a * 4));
                    if !q.iter().all(|x| x.is_finite()) {
                        return Ok((Vec::new(), false));
                    }
                    buf.extend_from_slice(&src[k..k + 12]);
                }
            }
            predict(&weights[j][..r], &samples)
        } else {
            [0; 3]
        };
        for (k, p) in pred.into_iter().enumerate() {
            let d = word(row, k * 4).wrapping_sub(p);
            let u = (d << 1) ^ ((d as i32 >> 31) as u32);
            bits += (32 - u.leading_zeros()) as usize;
            let at = i * 32 + k * 4;
            let reference = if base.len() == src.len() {
                word(base, at)
            } else if i == 0 {
                0
            } else {
                word(src, at - 32)
            };
            let diff = word(row, 4 * k).wrapping_sub(reference);
            control += (32 - ((diff << 1) ^ ((diff as i32 >> 31) as u32)).leading_zeros()) as usize;
            for (b, x) in u.to_le_bytes().into_iter().enumerate() {
                planes[n * (4 * k + b) + i] = x;
            }
        }
    }
    if pos * 8 + bits >= (n * 45).min(control) {
        return Ok((Vec::new(), false));
    }
    buf.extend_from_slice(&planes);
    if !reuse {
        for (i, row) in src.chunks_exact(32).enumerate() {
            if !uniform || i < offset || i >= offset + m * l || (i - offset).is_multiple_of(l) {
                buf.extend_from_slice(&row[12..]);
            }
        }
    }
    let packet = z.compress(&buf, 1)?;
    if packet.len() >= n * 14 {
        return Ok((Vec::new(), false));
    }
    Ok((packet, reuse))
}

pub(super) fn decode(
    packet: &[u8],
    base: &[u8],
    n: usize,
    z: &mut ZstdCodec,
    out: &mut Vec<u8>,
) -> Result<()> {
    let len = z.frame_content_size(packet)?;
    check(
        (64..=crate::MAX_RECORDS as usize).contains(&n)
            && len >= 16
            && len <= (16 + 38 * n + MAX * RANK * 4) as u64,
        BAD,
    )?;
    let mut raw = vec![0; len as usize];
    z.decompress_exact(packet, &mut raw)?;
    let l = word(&raw, 0) as usize;
    let offset = word(&raw, 4) as usize;
    let r = word(&raw, 8) as usize;
    let mode = word(&raw, 12);
    check(
        (8..=MAX).contains(&l)
            && l <= n / 8
            && offset < l
            && (2..=RANK.min(l / 2)).contains(&r)
            && mode <= 2,
        BAD,
    )?;
    let m = (n - offset) / l;
    let start = 16 + 4 * l * r;
    let pos = start + m * r * 12;
    let tails = match mode {
        0 => n,
        1 => 0,
        _ => n - m * l + m,
    };
    check(
        raw.len() == pos + 12 * n + 20 * tails && (mode != 1 || base.len() == n * 32),
        BAD,
    )?;
    let mut weights = vec![[0.; RANK]; l];
    for (j, w) in weights.iter_mut().enumerate() {
        for (k, x) in w[..r].iter_mut().enumerate() {
            *x = scalar(&raw, 16 + 4 * (j * r + k));
            check(x.is_finite(), BAD)?;
        }
    }
    let planes: [&[u8]; 12] = core::array::from_fn(|i| &raw[pos + i * n..pos + (i + 1) * n]);
    let materials = if mode == 1 {
        base
    } else {
        &raw[pos + 12 * n..]
    };
    out.resize(n * 32, 0);
    // Isolate complete patches so the inner loop has no boundary checks
    // for partial groups or coefficient reloads.
    let mut sample_rows = raw[start..pos].chunks_exact(12 * r);
    for (cursor, group) in out[offset * 32..].chunks_exact_mut(l * 32).enumerate() {
        let sample = sample_rows.next().ok_or(crate::Error::Invalid(BAD))?;
        let mut pts = [[0.; 3]; RANK];
        for (x, row) in pts.iter_mut().zip(sample.chunks_exact(12)) {
            *x = [scalar(row, 0), scalar(row, 4), scalar(row, 8)];
            check(x.iter().all(|q| q.is_finite()), BAD)?;
        }
        let begin = offset + cursor * l;
        let attr = if mode == 2 {
            &materials[(offset + cursor) * 20..][..20]
        } else {
            &[]
        };
        let draw = |dst: &mut [u8], rank: usize| {
            for (j, (q, w)) in dst.chunks_exact_mut(32).zip(&weights).enumerate() {
                let pred = predict(&w[..rank], &pts[..rank]);
                write(q, begin + j, pred, &planes);
                let tail = match mode {
                    0 => &materials[(begin + j) * 20..][..20],
                    1 => &materials[(begin + j) * 32 + 12..][..20],
                    _ => attr,
                };
                q[12..].copy_from_slice(tail);
            }
        };
        // Fixed slices let LLVM unroll the dot products without changing
        // term order. Higher ranks keep the generic path.
        match r {
            2 => draw(group, 2),
            3 => draw(group, 3),
            4 => draw(group, 4),
            _ => draw(group, r),
        }
    }
    // Literal geometry outside the complete patches still has residuals.
    for i in (0..offset).chain(offset + m * l..n) {
        let row = &mut out[32 * i..32 * i + 32];
        write(row, i, [0; 3], &planes);
        let at = match mode {
            1 => i * 32 + 12,
            2 if i >= offset => (i - m * l + m) * 20,
            _ => i * 20,
        };
        row[12..].copy_from_slice(&materials[at..at + 20]);
    }
    Ok(())
}

#[inline(always)]
fn write(row: &mut [u8], i: usize, [x, y, z]: [u32; 3], planes: &[&[u8]; 12]) {
    let fix = |k: usize, p: u32| {
        let u = u32::from_le_bytes([
            planes[k][i],
            planes[k + 1][i],
            planes[k + 2][i],
            planes[k + 3][i],
        ]);
        p.wrapping_add((u >> 1) ^ 0u32.wrapping_sub(u & 1))
            .to_le_bytes()
    };
    row[..4].copy_from_slice(&fix(0, x));
    row[4..8].copy_from_slice(&fix(4, y));
    row[8..12].copy_from_slice(&fix(8, z));
}
