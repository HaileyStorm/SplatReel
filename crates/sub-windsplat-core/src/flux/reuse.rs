//! Copy runs from an independent anchor. The locator is encoder-only: a
//! collision can shorten a run, but full comparisons decide every match.
//! One Zstd frame contains the edit count, tagged spans and four trailing
//! colour-difference planes. Sparse spans name only their changed records.
use crate::error::{check, Error, Result};
use crate::{FrameDecoder, FrameEncoder, ZstdCodec, MAX_RECORDS};
use alloc::{vec, vec::Vec};

const BAD: &str = "Invalid Flux reuse packet";
const LITERAL: usize = 0;
const COPY: usize = 1;
const SPARSE: usize = 2;
const DENSE: usize = 3;

fn put(dst: &mut Vec<u8>, mut x: usize) {
    while x >= 128 {
        dst.push(x as u8 | 128);
        x >>= 7;
    }
    dst.push(x as u8);
}

fn get(src: &mut &[u8]) -> Result<usize> {
    let mut x = 0;
    for shift in [0, 7, 14, 21] {
        let (&b, tail) = src.split_first().ok_or(Error::Invalid(BAD))?;
        *src = tail;
        x |= usize::from(b & 127) << shift;
        if b < 128 {
            check(shift == 0 || b != 0, BAD)?;
            return Ok(x);
        }
    }
    Err(Error::Invalid(BAD))
}

#[inline]
fn key(r: &[u8]) -> usize {
    let xy = u64::from_le_bytes(r[..8].try_into().unwrap());
    let z = u32::from_le_bytes(r[8..12].try_into().unwrap());
    (xy.wrapping_add(u64::from(z).rotate_left(19))
        .wrapping_mul(0x9e3779b97f4a7c15)
        >> 32) as usize
}

#[inline]
fn same(a: &[u8], b: &[u8], c: usize) -> bool {
    a[..c] == b[..c] && a[c + 4..] == b[c + 4..]
}

fn index(base: &[u8], w: usize, step: usize) -> Vec<u32> {
    let slots = (base.len() / w).div_ceil(step).next_power_of_two() * 2;
    let mut tab = vec![u32::MAX; slots];
    for (j, r) in base.chunks_exact(w).enumerate().step_by(step) {
        tab[key(r) & (slots - 1)] = j as u32;
    }
    tab
}

fn promising(input: &[u8], base: &[u8], w: usize, c: usize) -> bool {
    let n = input.len() / w;
    let m = base.len() / w;
    if n < 32 || m < 16 {
        return false;
    }
    let mut hits = 0;
    for i in 0..16 {
        let p = (i * n.min(m) / 16) * w;
        hits += usize::from(same(&input[p..p + w], &base[p..p + w], c));
    }
    if hits >= 6 {
        return true;
    }
    // Look for displaced runs without touching every record. A contiguous
    // 64-record window contains one candidate from every anchor phase.
    let step = (m / 16).clamp(1, 64);
    let tab = index(base, w, step);
    hits = 0;
    for i in 0..16 {
        let first = (i * n / 16).min(n.saturating_sub(step));
        for r in input[first * w..].chunks_exact(w).take(step) {
            let j = tab[key(r) & (tab.len() - 1)] as usize;
            if j < m && same(r, &base[j * w..(j + 1) * w], c) {
                hits += 1;
                break;
            }
        }
        if hits >= 4 {
            return true;
        }
    }
    false
}

pub(super) fn encode(
    input: &[u8],
    base: &[u8],
    stride: usize,
    z: &mut ZstdCodec,
) -> Result<Vec<u8>> {
    let w = stride;
    check(
        matches!(w, 16 | 32)
            && input.len().is_multiple_of(w)
            && base.len().is_multiple_of(w)
            && input.len() / w <= MAX_RECORDS as usize
            && base.len() / w <= MAX_RECORDS as usize,
        BAD,
    )?;
    let c = if w == 16 { 12 } else { 24 };
    if !promising(input, base, w, c) {
        return Ok(Vec::new());
    }
    let (n, m) = (input.len() / w, base.len() / w);
    let mut tab = None;
    let mut ops = vec![0; 4];
    let mut lanes: [Vec<u8>; 4] = Default::default();
    let mut changed = Vec::new();
    let (mut i, mut next, mut start, mut matched) = (0, 0, 0, 0);
    while i < n {
        let r = &input[i * w..(i + 1) * w];
        let valid = |j: usize| j < m && same(r, &base[j * w..(j + 1) * w], c);
        let j = if valid(next) {
            next
        } else if valid(i) {
            i
        } else {
            let t = tab.get_or_insert_with(|| index(base, w, 1));
            let loc = t[key(r) & (t.len() - 1)] as usize;
            if !valid(loc) {
                i += 1;
                continue;
            }
            loc
        };
        if i > start {
            put(&mut ops, (i - start) << 2);
            ops.extend_from_slice(&input[start * w..i * w]);
        }
        changed.clear();
        let mut len = 0;
        for (a, b) in input[i * w..]
            .chunks_exact(w)
            .zip(base[j * w..].chunks_exact(w))
        {
            if a != b {
                if !same(a, b, c) {
                    break;
                }
                changed.push(len);
            }
            len += 1;
        }
        let tag = if changed.is_empty() {
            COPY
        } else if changed.len() * 4 < len {
            SPARSE
        } else {
            DENSE
        };
        put(&mut ops, (len << 2) | tag);
        put(&mut ops, j);
        let mut tint = |k: usize| {
            let a = &input[(i + k) * w + c..];
            let b = &base[(j + k) * w + c..];
            let g = a[1].wrapping_sub(b[1]);
            lanes[0].push(a[0].wrapping_sub(b[0]).wrapping_sub(g));
            lanes[1].push(g);
            lanes[2].push(a[2].wrapping_sub(b[2]).wrapping_sub(g));
            lanes[3].push(a[3].wrapping_sub(b[3]));
        };
        if tag == SPARSE {
            put(&mut ops, changed.len());
            let mut prev = 0;
            for &k in &changed {
                put(&mut ops, k - prev);
                prev = k + 1;
                tint(k);
            }
        } else if tag == DENSE {
            for k in 0..len {
                tint(k)
            }
        }
        i += len;
        matched += len;
        start = i;
        next = j + len;
    }
    if matched * 5 < n * 3 {
        return Ok(Vec::new());
    }
    if start < n {
        put(&mut ops, (n - start) << 2);
        ops.extend_from_slice(&input[start * w..]);
    }
    ops[..4].copy_from_slice(&(lanes[0].len() as u32).to_le_bytes());
    for l in lanes {
        ops.extend_from_slice(&l)
    }
    let packet = z.compress(&ops, 1)?;
    Ok(if packet.len() * 4 < input.len() {
        packet
    } else {
        Vec::new()
    })
}

pub(super) fn decode(
    packet: &[u8],
    base: &[u8],
    stride: usize,
    n: usize,
    z: &mut ZstdCodec,
    out: &mut Vec<u8>,
) -> Result<()> {
    let w = stride;
    check(
        matches!(w, 16 | 32)
            && (1..=MAX_RECORDS as usize).contains(&n)
            && !base.is_empty()
            && base.len().is_multiple_of(w)
            && base.len() / w <= MAX_RECORDS as usize,
        BAD,
    )?;
    let c = if w == 16 { 12 } else { 24 };
    let size = z.frame_content_size(packet)?;
    // At most four tag bytes per literal. A matched record needs at most
    // four tag bytes, three offset bytes, sparse count/gap and four deltas.
    check((5..=(4 + n * (w + 4)) as u64).contains(&size), BAD)?;
    let mut raw = vec![0; size as usize];
    z.decompress_exact(packet, &mut raw)?;
    let count = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    check(count <= n && count * 4 <= raw.len() - 4, BAD)?;
    let (mut ops, lanes) = raw[4..].split_at(raw.len() - 4 - count * 4);
    out.clear();
    out.reserve(n * w);
    let mut at = 0;
    while out.len() < n * w {
        let op = get(&mut ops)?;
        let len = op >> 2;
        let tag = op & 3;
        check(len > 0 && len <= n - out.len() / w, BAD)?;
        if tag == LITERAL {
            let (lit, tail) = ops.split_at_checked(len * w).ok_or(Error::Invalid(BAD))?;
            out.extend_from_slice(lit);
            ops = tail;
            continue;
        }
        let j = get(&mut ops)?;
        check(j + len <= base.len() / w, BAD)?;
        let start = out.len();
        out.extend_from_slice(&base[j * w..(j + len) * w]);
        if tag == COPY {
            continue;
        }
        let edits = if tag == DENSE { len } else { get(&mut ops)? };
        check(edits > 0 && edits <= len && edits <= count - at, BAD)?;
        let mut k = 0;
        for p in at..at + edits {
            if tag == SPARSE {
                k += get(&mut ops)?;
                check(k < len, BAD)?
            }
            let color = &mut out[start + k * w + c..][..4];
            let g = lanes[count + p];
            color[0] = color[0].wrapping_add(lanes[p]).wrapping_add(g);
            color[1] = color[1].wrapping_add(g);
            color[2] = color[2].wrapping_add(lanes[2 * count + p]).wrapping_add(g);
            color[3] = color[3].wrapping_add(lanes[3 * count + p]);
            k += 1;
        }
        at += edits;
    }
    check(at == count && ops.is_empty(), BAD)
}
