//! Periodic patches in ordered float splats. A closed cross section of a
//! parametric mesh often has two coordinates even and one odd around a seam.
//! Discover that symmetry *from the words*, then encode its first harmonic
//! and the exact signed distances in IEEE bit space. Never evaluate trig at
//! decode. A failed fit just joins the ordinary finite-difference stream.
//!
//! One Zstandard frame. Little-endian payload: period, block count (u32),
//! cosine and sine of the phase step (f64), sorted starts (u32 each),
//! six 48-bit coefficients per block (high bytes of binary64), correction
//! length (u32) and events, 12 byte planes of zigzag fourth differences for
//! the remaining XYZ words, then a u32 material selector and its data.
//! Selector 1: RGB palette and footprint runs. Selector 2: RGB deltas on
//! non-harmonic rows only. Otherwise each set bit in 12..32 selects a byte
//! plane relative to the anchor or previous record. Integer additions wrap.
use crate::error::{check, Error, Result};
use crate::{FrameDecoder, FrameEncoder, ZstdCodec};
use alloc::vec;
use alloc::vec::Vec;

const MAX_PERIOD: usize = 512;
const MIN_PERIOD: usize = 16;
const BAD: &str = "Invalid harmonic packet";
const STRIDE: usize = 32;

#[inline]
fn word(b: &[u8], k: usize) -> u32 {
    u32::from_le_bytes(b[k..k + 4].try_into().unwrap())
}

fn discover(input: &[u8]) -> Option<(usize, Vec<usize>)> {
    let n = input.len() / STRIDE;
    let mut centers = Vec::new();
    let mut count = [0usize; MAX_PERIOD + 1];
    let xy = |i: usize| &input[i * STRIDE..i * STRIDE + 8];
    for i in 2..n.saturating_sub(2) {
        if xy(i - 1) == xy(i + 1) && xy(i - 2) == xy(i + 2) && xy(i) != xy(i + 1) {
            if let Some(&prev) = centers.last() {
                let p: usize = i - prev;
                if (MIN_PERIOD..=MAX_PERIOD).contains(&p) && p.is_multiple_of(2) {
                    count[p] += 1;
                }
            }
            centers.push(i);
        }
    }
    let period = (MIN_PERIOD..=MAX_PERIOD).max_by_key(|&p| count[p])?;
    if count[period] < 2 || period * count[period] < n / 8 {
        return None;
    }
    Some((period, centers))
}

// Only the step is sent. Plain IEEE binary64 operations have no implicit FMA.
// Invalid coefficients cannot create NaN-dependent bit patterns.
fn basis(p: usize, dc: f64, ds: f64) -> Vec<[f64; 2]> {
    let (mut c, mut s) = (1., 0.);
    (0..p)
        .map(|_| {
            let v = [c, s];
            (c, s) = (dc * c - ds * s, ds * c + dc * s);
            v
        })
        .collect()
}

#[inline]
fn predict(a: &[f64; 6], u: [f64; 2]) -> [u32; 3] {
    [
        ((a[0] + a[3] * u[0]) as f32).to_bits(),
        ((a[1] + a[4] * u[0]) as f32).to_bits(),
        ((a[2] + a[5] * u[1]) as f32).to_bits(),
    ]
}

fn fit(
    records: &[u8],
    table: &[[f64; 2]],
    params: &mut Vec<u8>,
    corrections: &mut Vec<u8>,
) -> bool {
    let mut a = [0.; 6];
    for (r, &[c, s]) in records.chunks_exact(STRIDE).zip(table) {
        let x = f32::from_bits(word(r, 0)) as f64;
        let y = f32::from_bits(word(r, 4)) as f64;
        let z = f32::from_bits(word(r, 8)) as f64;
        a[0] += x;
        a[1] += y;
        a[2] += z;
        a[3] += c * x;
        a[4] += c * y;
        a[5] += s * z;
    }
    // The constant and fundamental are orthogonal on a complete cycle.
    for (i, v) in a.iter_mut().enumerate() {
        *v *= (if i < 3 { 1. } else { 2. }) / table.len() as f64;
        if !v.is_finite() {
            return false;
        }
    }
    // A rounded sample defines a strip in the (offset, amplitude)
    // plane, not a point. Project a miss to its nearest rounding
    // boundary, then test the stored coefficients for exact agreement.
    // A 5% overstep places the estimate just inside that rounding cell.
    for (r, &[c, s]) in records.chunks_exact(STRIDE).zip(table) {
        for (k, u) in [c, c, s].into_iter().enumerate() {
            let est = a[k] + a[3 + k] * u;
            let target = f32::from_bits(word(r, 4 * k));
            if est as f32 != target {
                let adj = if f64::from(target) > est {
                    target.next_down()
                } else {
                    target.next_up()
                };
                if adj.is_finite() {
                    let error = (f64::from(target) + f64::from(adj)) * 0.5 - est;
                    let d = 1.05 * error / (1. + u * u);
                    a[k] += d;
                    a[3 + k] += d * u;
                }
            }
        }
    }
    for v in &mut a {
        *v = f64::from_bits(v.to_bits().wrapping_add(0x8000) & !0xffff);
        if !v.is_finite() || v.abs() >= 1e40 {
            return false;
        }
    }
    let old = corrections.len();
    for (r, &u) in records.chunks_exact(STRIDE).zip(table) {
        for (k, t) in predict(&a, u).into_iter().enumerate() {
            let d = word(r, 4 * k).wrapping_sub(t) as i32;
            if d != d as i8 as i32 {
                corrections.truncate(old);
                return false;
            }
            corrections.push(d as u8);
        }
    }
    for v in a {
        params.extend_from_slice(&v.to_le_bytes()[2..])
    }
    true
}

// Most painted surfaces have many pigments but very few distinct
// footprints. Store runs for scale + quaternion, independently of paint.
const PALETTE: u32 = 1;
const RGB_GAPS: u32 = 2;
const RGB_MASK: u32 = 0x0700_0000;
fn palette_key(input: &[u8], raw: &mut Vec<u8>) -> bool {
    let n = input.len() / STRIDE;
    let mut runs = Vec::new();
    let mut rgb = Vec::with_capacity(n);
    let mut prior = &[][..];
    for (i, r) in input.chunks_exact(STRIDE).enumerate() {
        if prior.is_empty() || r[12..24] != prior[12..24] || r[28..] != prior[28..] {
            if runs.len() >= n / 32 {
                return false;
            }
            runs.push(i);
            prior = r;
        }
        rgb.push(word(r, 24) & 0xff_ffff);
    }
    rgb.sort_unstable();
    rgb.dedup();
    if rgb.len() > 4096 || rgb.len() > n / 4 {
        return false;
    }
    raw.extend_from_slice(&PALETTE.to_le_bytes());
    raw.extend_from_slice(&(rgb.len() as u32).to_le_bytes());
    for color in &rgb {
        raw.extend_from_slice(&color.to_le_bytes()[..3]);
    }
    let pos = raw.len();
    raw.resize(pos + n * 3, 0);
    let mut prev = 0u16;
    for (i, r) in input.chunks_exact(STRIDE).enumerate() {
        let rank = rgb.binary_search(&(word(r, 24) & 0xff_ffff)).unwrap() as u16;
        let [lo, hi] = rank.wrapping_sub(prev).to_le_bytes();
        prev = rank;
        raw[pos + i] = lo;
        raw[pos + n + i] = hi;
        raw[pos + 2 * n + i] = r[27];
    }
    runs.push(n);
    for pair in runs.windows(2) {
        let r = &input[pair[0] * STRIDE..];
        raw.extend_from_slice(&((pair[1] - pair[0]) as u32).to_le_bytes());
        raw.extend_from_slice(&r[12..24]);
        raw.extend_from_slice(&r[28..32]);
    }
    true
}

fn unpack_palette(mut src: &[u8], out: &mut [u8], n: usize) -> Result<()> {
    let colors = word(take(&mut src, 4)?, 0) as usize;
    check((1..=4096).contains(&colors) && colors <= n / 4, BAD)?;
    let palette = take(&mut src, colors * 3)?;
    let low = take(&mut src, n)?;
    let high = take(&mut src, n)?;
    let alpha = take(&mut src, n)?;
    check(
        src.len().is_multiple_of(20) && src.len() / 20 <= n / 32,
        BAD,
    )?;
    let mut first = 0;
    let mut rank = 0u16;
    for run in src.chunks_exact(20) {
        let len = word(run, 0) as usize;
        check(len > 0 && len <= n - first, BAD)?;
        let end = first + len;
        for (i, r) in (first..end).zip(out[first * STRIDE..end * STRIDE].chunks_exact_mut(STRIDE)) {
            rank = rank.wrapping_add(u16::from_le_bytes([low[i], high[i]]));
            let k = usize::from(rank) * 3;
            let color = palette.get(k..k + 3).ok_or(Error::Invalid(BAD))?;
            r[12..24].copy_from_slice(&run[4..16]);
            r[24..27].copy_from_slice(color);
            r[27] = alpha[i];
            r[28..].copy_from_slice(&run[16..]);
        }
        first = end;
    }
    check(first == n, BAD)
}

pub(super) fn encode(input: &[u8], base: &[u8], z: &mut ZstdCodec) -> Result<Vec<u8>> {
    if !input.len().is_multiple_of(STRIDE)
        || input.len() / STRIDE > crate::MAX_RECORDS as usize
        || (!base.is_empty() && input.len() != base.len())
    {
        return Ok(Vec::new());
    }
    let Some((period, centers)) = discover(input) else {
        return Ok(Vec::new());
    };
    let n = input.len() / STRIDE;
    let (ds, dc) = (std::f64::consts::TAU / period as f64).sin_cos();
    let table = basis(period, dc, ds);
    let mut params = Vec::new();
    let mut corrections = Vec::with_capacity(3 * n);
    let mut starts = Vec::new();
    let mut next = 0;
    for center in centers {
        if center < period / 2 + next || center + period / 2 > n {
            continue;
        }
        let start = center - period / 2;
        let rows = &input[start * STRIDE..(start + period) * STRIDE];
        if fit(rows, &table, &mut params, &mut corrections) {
            starts.push(start);
            next = start + period;
        }
    }
    let covered = starts.len() * period;
    if covered < n / 8 || covered == 0 {
        return Ok(Vec::new());
    }
    let left = n - covered;
    let mut raw = Vec::with_capacity(n * 16);
    raw.extend_from_slice(&(period as u32).to_le_bytes());
    raw.extend_from_slice(&(starts.len() as u32).to_le_bytes());
    raw.extend_from_slice(&dc.to_le_bytes());
    raw.extend_from_slice(&ds.to_le_bytes());
    for &i in &starts {
        raw.extend_from_slice(&(i as u32).to_le_bytes());
    }
    raw.extend_from_slice(&params);
    // Sparse bit-exact rounding fixes: gap in output words, then +/- 1.
    // Byte 254 advances 127 words, 255 carries an explicit gap and i8.
    let marker = raw.len();
    raw.extend_from_slice(&[0; 4]);
    let mut cursor = 0;
    for (&start, block) in starts.iter().zip(corrections.chunks_exact(3 * period)) {
        for (i, &d) in block.iter().enumerate() {
            if d == 0 {
                continue;
            }
            let idx = (start + i / 3) * 8 + i % 3;
            let mut gap = idx - cursor;
            while gap >= 127 {
                raw.push(254);
                gap -= 127;
            }
            match d {
                1 | 255 => raw.push((gap as u8) * 2 + (d >> 7)),
                _ => raw.extend_from_slice(&[255, gap as u8, d]),
            }
            cursor = idx + 1;
        }
    }
    let bytes = (raw.len() - marker - 4) as u32;
    raw[marker..marker + 4].copy_from_slice(&bytes.to_le_bytes());
    if bytes as usize > 6 * covered {
        return Ok(Vec::new());
    }
    let pos = raw.len();
    raw.resize(pos + left * 12, 0);
    let mut from = 0;
    let mut j = 0;
    let mut hist = [[0u32; 4]; 3];
    for &to in starts.iter().chain([n].iter()) {
        for row in input[from * STRIDE..to * STRIDE].chunks_exact(STRIDE) {
            for (k, h) in hist.iter_mut().enumerate() {
                let mut v = word(row, k * 4);
                for prev in h {
                    let t = v;
                    v = v.wrapping_sub(*prev);
                    *prev = t;
                }
                let v = (v << 1) ^ ((v as i32 >> 31) as u32);
                for (b, x) in v.to_le_bytes().into_iter().enumerate() {
                    raw[pos + (4 * k + b) * left + j] = x;
                }
            }
            j += 1;
        }
        from = to + period;
    }
    if base.is_empty() && palette_key(input, &mut raw) {
        return z.compress(&raw, 1);
    }
    // OR together the changing bytes of the material. A single pass over
    // adjacent records avoids transposing a large, usually invariant tail.
    let mut changed = [0u8; 20];
    if base.is_empty() {
        changed.fill(255);
    } else {
        for (a, b) in input.chunks_exact(STRIDE).zip(base.chunks_exact(STRIDE)) {
            for (k, v) in changed.iter_mut().enumerate() {
                *v |= a[12 + k] ^ b[12 + k];
            }
        }
    }
    let mask = changed
        .iter()
        .enumerate()
        .fold(0u32, |m, (k, &v)| m | (u32::from(v != 0) << (k + 12)));
    // If all modeled patches retain their color, their geometry already
    // identifies where material changes can be skipped. Each remaining
    // triple stores dR, dG-dR and dB-dR, touching the output once.
    if mask == RGB_MASK
        && starts.iter().all(|&i| {
            let range = i * STRIDE..(i + period) * STRIDE;
            input[range.clone()]
                .chunks_exact(STRIDE)
                .zip(base[range].chunks_exact(STRIDE))
                .all(|(a, b)| a[24..27] == b[24..27])
        })
    {
        raw.extend_from_slice(&RGB_GAPS.to_le_bytes());
        let mut from = 0;
        for &to in starts.iter().chain([n].iter()) {
            for i in from..to {
                let p = i * STRIDE + 24;
                let r = input[p].wrapping_sub(base[p]);
                let g = input[p + 1].wrapping_sub(base[p + 1]);
                let b = input[p + 2].wrapping_sub(base[p + 2]);
                raw.extend_from_slice(&[r, g.wrapping_sub(r), b.wrapping_sub(r)]);
            }
            from = to + period;
        }
        return z.compress(&raw, 1);
    }
    raw.extend_from_slice(&mask.to_le_bytes());
    for k in 12..32 {
        if mask & (1 << k) == 0 {
            continue;
        }
        let dst = raw.len();
        raw.resize(dst + n, 0);
        if base.is_empty() {
            let mut prev = 0;
            for (d, row) in raw[dst..].iter_mut().zip(input.chunks_exact(STRIDE)) {
                *d = row[k].wrapping_sub(prev);
                prev = row[k];
            }
        } else {
            for ((d, row), anchor) in raw[dst..]
                .iter_mut()
                .zip(input.chunks_exact(STRIDE))
                .zip(base.chunks_exact(STRIDE))
            {
                *d = row[k].wrapping_sub(anchor[k]);
            }
        }
    }
    z.compress(&raw, 1)
}

fn take<'a>(src: &mut &'a [u8], length: usize) -> Result<&'a [u8]> {
    let (out, tail) = src.split_at_checked(length).ok_or(Error::Invalid(BAD))?;
    *src = tail;
    Ok(out)
}

pub(super) fn decode(
    packet: &[u8],
    base: &[u8],
    n: usize,
    z: &mut ZstdCodec,
    out: &mut Vec<u8>,
) -> Result<()> {
    check(
        n <= crate::MAX_RECORDS as usize && (base.is_empty() || base.len() == n * STRIDE),
        BAD,
    )?;
    let len = z.frame_content_size(packet)?;
    check(len <= (n * STRIDE + 32) as u64 && len >= 32, BAD)?;
    let mut raw = vec![0; len as usize];
    z.decompress_exact(packet, &mut raw)?;
    let mut s = raw.as_slice();
    let header = take(&mut s, 24)?;
    let p = word(header, 0) as usize;
    let blocks = word(header, 4) as usize;
    let dc = f64::from_le_bytes(header[8..16].try_into().unwrap());
    let ds = f64::from_le_bytes(header[16..24].try_into().unwrap());
    check(
        (MIN_PERIOD..=MAX_PERIOD).contains(&p)
            && blocks > 0
            && blocks <= n / p
            && (dc * dc + ds * ds - 1.).abs() < 1e-10,
        BAD,
    )?;
    let table = basis(p, dc, ds);
    let starts = take(&mut s, 4 * blocks)?;
    let params = take(&mut s, 36 * blocks)?;
    let edits_len = word(take(&mut s, 4)?, 0) as usize;
    check(edits_len <= 6 * p * blocks, BAD)?;
    let mut edits = take(&mut s, edits_len)?;
    let left = n - p * blocks;
    let planar = take(&mut s, 12 * left)?;
    let mask = word(take(&mut s, 4)?, 0);
    match mask {
        PALETTE => check(base.is_empty(), BAD)?,
        RGB_GAPS => check(!base.is_empty() && s.len() == 3 * left, BAD)?,
        _ => check(
            mask & 0xfff == 0
                && (!base.is_empty() || mask == 0xffff_f000)
                && s.len() == n * mask.count_ones() as usize,
            BAD,
        )?,
    }
    out.resize(n * STRIDE, 0);

    let mut from = 0;
    let mut j = 0;
    let mut hist = [[0u32; 4]; 3];
    for i in 0..=blocks {
        let to = if i == blocks {
            n
        } else {
            word(starts, 4 * i) as usize
        };
        check(to >= from && to <= n && to - from <= left - j, BAD)?;
        if to != from {
            // Adjacent bytes in each plane are independent, even across
            // patch boundaries. Slice once for the whole literal run.
            let len = to - from;
            let lanes: [&[u8]; 12] =
                core::array::from_fn(|k| &planar[k * left + j..k * left + j + len]);
            let rgb = if mask == RGB_GAPS {
                take(&mut s, len * 3)?
            } else {
                &[]
            };
            for (i, row) in out[from * STRIDE..to * STRIDE]
                .chunks_exact_mut(STRIDE)
                .enumerate()
            {
                let mut restore = |k: usize| {
                    let h = &mut hist[k];
                    let d = u32::from_le_bytes([
                        lanes[k * 4][i],
                        lanes[k * 4 + 1][i],
                        lanes[k * 4 + 2][i],
                        lanes[k * 4 + 3][i],
                    ]);
                    let d = (d >> 1) ^ 0u32.wrapping_sub(d & 1);
                    h[3] = h[3].wrapping_add(d);
                    h[2] = h[2].wrapping_add(h[3]);
                    h[1] = h[1].wrapping_add(h[2]);
                    h[0] = h[0].wrapping_add(h[1]);
                    h[0].to_le_bytes()
                };
                row[0..4].copy_from_slice(&restore(0));
                row[4..8].copy_from_slice(&restore(1));
                row[8..12].copy_from_slice(&restore(2));
                if !base.is_empty() {
                    let k = (from + i) * STRIDE;
                    row[12..].copy_from_slice(&base[k + 12..k + 32]);
                    if mask == RGB_GAPS {
                        let d = rgb[i * 3];
                        row[24] = row[24].wrapping_add(d);
                        row[25] = row[25].wrapping_add(d).wrapping_add(rgb[i * 3 + 1]);
                        row[26] = row[26].wrapping_add(d).wrapping_add(rgb[i * 3 + 2]);
                    }
                }
            }
            j += len;
        }
        if i == blocks {
            break;
        }
        check(to + p <= n, BAD)?;
        let mut a = [0.; 6];
        for (v, b) in a.iter_mut().zip(params[i * 36..].chunks_exact(6)) {
            let mut f = [0; 8];
            f[2..].copy_from_slice(b);
            *v = f64::from_le_bytes(f);
            check(v.abs() < 1e40, BAD)?;
        }
        let rows = &mut out[to * STRIDE..(to + p) * STRIDE];
        for (j, (r, &u)) in rows.chunks_exact_mut(STRIDE).zip(&table).enumerate() {
            let [x, y, z] = predict(&a, u);
            r[0..4].copy_from_slice(&x.to_le_bytes());
            r[4..8].copy_from_slice(&y.to_le_bytes());
            r[8..12].copy_from_slice(&z.to_le_bytes());
            if !base.is_empty() {
                let k = (to + j) * STRIDE;
                r[12..].copy_from_slice(&base[k + 12..k + 32]);
            }
        }
        from = to + p;
    }
    let mut at = 0usize;
    while let Some((&code, rest)) = edits.split_first() {
        edits = rest;
        let d = match code {
            254 => {
                at += 127;
                check(at < n * 8 && !edits.is_empty(), BAD)?;
                continue;
            }
            255 => {
                let pair = take(&mut edits, 2)?;
                at += pair[0] as usize;
                pair[1] as i8 as i32
            }
            _ => {
                at += usize::from(code >> 1);
                1 - 2 * i32::from(code & 1)
            }
        };
        check(at < n * 8 && at % 8 < 3, BAD)?;
        let pos = at * 4;
        let v = word(out, pos).wrapping_add_signed(d);
        out[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
        at += 1;
    }
    if mask == PALETTE {
        return unpack_palette(s, out, n);
    }
    if mask == RGB_GAPS {
        return check(s.is_empty(), BAD);
    }
    let mut lanes = mask;
    while lanes != 0 {
        let k = lanes.trailing_zeros() as usize;
        lanes &= lanes - 1;
        let lane = take(&mut s, n)?;
        if base.is_empty() {
            let mut prev = 0u8;
            for (r, x) in out.chunks_exact_mut(STRIDE).zip(lane) {
                prev = prev.wrapping_add(*x);
                r[k] = prev;
            }
        } else {
            for (r, x) in out.chunks_exact_mut(STRIDE).zip(lane) {
                r[k] = r[k].wrapping_add(*x);
            }
        }
    }
    Ok(())
}
