//! Four interleaved rANS states per byte plane. Models live in the shared
//! compressed header; the already dense words in the body bypass Zstd.

use crate::error::{check, Error, Result};
use crate::rans::{
    context::refine,
    paint::{BITS, LOWER, TOTAL},
};
use alloc::{vec, vec::Vec};

const BAD: Error = Error::Invalid("Invalid SplatReel entropy lane");
const MASK: u32 = TOTAL - 1;

// Place small signed residuals next to one another in the header. The
// cumulative distribution itself stays in *unsigned* order.
#[inline]
fn symbol(rank: u8) -> usize {
    ((rank >> 1) ^ (0u8.wrapping_sub(rank & 1))) as usize
}

fn write_model(freq: &[u32; 256], header: &mut Vec<u8>) {
    let last = (0..=u8::MAX).rev().find(|&j| freq[symbol(j)] != 0).unwrap();
    header.push(last);
    // The last populated bin receives the remaining mass.
    for j in 0..last {
        let f = freq[symbol(j)];
        if f < 128 {
            header.push(f as u8);
        } else {
            header.extend_from_slice(&[(f as u8) | 128, (f >> 7) as u8]);
        }
    }
}

fn byte(src: &mut &[u8]) -> Result<u8> {
    let (&b, rest) = src.split_first().ok_or(BAD)?;
    *src = rest;
    Ok(b)
}

fn read_model(src: &mut &[u8], table: &mut [u32]) -> Result<()> {
    let last = byte(src)?;
    let mut freq = [0u32; 256];
    let mut rem = TOTAL;
    for j in 0..last {
        let mut f = u32::from(byte(src)?);
        if f >= 128 {
            let hi = u32::from(byte(src)?);
            check(hi != 0, "Noncanonical SplatReel frequency")?;
            f = (f & 127) | (hi << 7);
        }
        check(f < rem, "Oversubscribed SplatReel model")?;
        freq[symbol(j)] = f;
        rem -= f;
    }
    freq[symbol(last)] = rem;
    let mut start = 0;
    for (s, width) in freq.into_iter().enumerate() {
        if width != 0 {
            let end = start + width;
            let entry = ((width - 1) << 20) | (start << 8) | s as u32;
            table[start as usize..end as usize].fill(entry);
            start = end;
        }
    }
    Ok(())
}

/// Contexts are determined by the index and *other*, already available
/// planes. Within a lane, the four lookups in a group are independent.
pub(super) fn encode<const N: usize>(
    symbols: &[u8],
    context: impl Fn(usize, &[u8]) -> usize,
    models: &mut Vec<u8>,
    body: &mut Vec<u8>,
    slots: &mut Vec<u16>,
) {
    let first = symbols.first().copied().unwrap_or(0);
    if symbols.iter().all(|&s| s == first) {
        models.extend_from_slice(&[0, 0, 0, 0, first]);
        return;
    }
    // The reverse pass reads one compact parameter index per symbol.
    // Reuse the storage across lanes and only classify each sample once.
    const { assert!(N <= 256) };
    let mut hist = vec![[0u32; 256]; N];
    slots.resize(symbols.len(), 0);
    for (i, (&s, slot)) in symbols.iter().zip(slots.iter_mut().rev()).enumerate() {
        let c = context(i, symbols);
        hist[c][s as usize] += 1;
        *slot = (c as u16) << 8 | u16::from(s);
    }
    let size_at = models.len();
    models.extend_from_slice(&[0; 4]);
    let mut params = vec![[(0u64, 0u32, 0u32); 256]; N];
    for (bins, row) in hist.iter_mut().zip(&mut params) {
        refine(bins);
        write_model(bins, models);
        let mut start = 0;
        for (&width, p) in bins.iter().zip(row) {
            if width != 0 {
                *p = ((1u64 << 44).div_ceil(u64::from(width)), width, start);
                start += width;
            }
        }
    }
    let mut state = [LOWER; 4];
    // Reverse-ordered indices double as the emitted word buffer.
    // A step emits at most one word, so end never passes the read head.
    let mut end = 0;
    for i in 0..slots.len() {
        let (inv, width, start) = params.as_flattened()[slots[i] as usize];
        let x = &mut state[(slots.len() - 1 - i) & 3];
        let flush = u32::from((*x >> (32 - BITS)) >= width);
        slots[end] = *x as u16;
        end += flush as usize;
        *x >>= 16 * flush;
        // x < width * 2^20: ceil(2^44/width) is exact here.
        let q = ((u64::from(*x) * inv) >> 44) as u32;
        *x += q * (TOTAL - width) + start;
    }
    let begin = body.len();
    body.reserve(16 + end * 2);
    for x in state {
        body.extend_from_slice(&x.to_le_bytes())
    }
    body.resize(begin + 16 + 2 * end, 0);
    for (dst, word) in body[begin + 16..].chunks_exact_mut(2).zip(&slots[..end]) {
        dst.copy_from_slice(&word.to_le_bytes())
    }
    models[size_at..size_at + 4].copy_from_slice(&((body.len() - begin) as u32).to_le_bytes());
}

#[inline(always)]
fn step(x: u32, table: &[u32], model: u16) -> (u32, u8) {
    let slot = x & MASK;
    let e = table[usize::from(model) | slot as usize];
    (
        ((x >> BITS) * (1 + (e >> 20))) + (slot - ((e >> 8) & MASK)),
        e as u8,
    )
}

#[inline(always)]
fn refill(x: u32, words: u64, consumed: u32) -> u32 {
    let word = (words >> (48 - 16 * consumed)) as u16;
    if x < LOWER {
        (x << 16) | u32::from(word)
    } else {
        x
    }
}

pub(super) fn decode<const N: usize>(
    symbols: &mut [u8],
    context: impl Fn(usize, &[u8]) -> usize,
    models: &mut &[u8],
    body: &mut &[u8],
    scratch: &mut Vec<u32>,
    selectors: &mut Vec<u16>,
) -> Result<()> {
    let (prefix, rest) = models.split_first_chunk::<4>().ok_or(BAD)?;
    *models = rest;
    let len = u32::from_le_bytes(*prefix) as usize;
    if len == 0 {
        symbols.fill(byte(models)?);
        return Ok(());
    }
    check(
        len >= 16 && len.is_multiple_of(2) && (len - 16) / 2 <= symbols.len(),
        "Invalid SplatReel lane length",
    )?;
    let (data, tail) = body.split_at_checked(len).ok_or(BAD)?;
    // read_model overwrites the entire active prefix. Keep the high-water
    // allocation even when the next lane has fewer contexts.
    let size = N * TOTAL as usize;
    if scratch.len() < size {
        scratch.resize(size, 0);
    }
    let table = &mut scratch[..size];
    for row in table.chunks_exact_mut(TOTAL as usize) {
        read_model(models, row)?;
    }
    let mut state = [0u32; 4];
    for (x, bytes) in state.iter_mut().zip(data.chunks_exact(4)) {
        *x = u32::from_le_bytes(bytes.try_into().unwrap());
        check(*x >= LOWER, "Invalid SplatReel initial state")?;
    }
    let mut pos = len;
    // Materialize the offsets separately: the context pass can run ahead
    // of all four dependent rANS state chains. One 16-bit index covers
    // up to 16 models, each with 4096 slots.
    const { assert!(N <= 16) };
    selectors.resize(symbols.len(), 0);
    for (i, dst) in selectors.iter_mut().enumerate() {
        *dst = (context(i, symbols) << BITS) as u16;
    }
    let mut i = 0;
    let [mut a, mut b, mut c, mut d] = state;
    for (dst, offsets) in symbols.chunks_exact_mut(4).zip(selectors.chunks_exact(4)) {
        let [m0, m1, m2, m3]: [u16; 4] = offsets.try_into().unwrap();
        let (x, u) = step(a, table, m0);
        let (y, v) = step(b, table, m1);
        let (z, w) = step(c, table, m2);
        let (t, r) = step(d, table, m3);
        dst.copy_from_slice(&[u, v, w, r]);
        // The state prefix provides safe look-behind even for zero words.
        // No refill is allowed to actually consume any of those 16 bytes.
        let words = u64::from_le_bytes(data[pos - 8..pos].try_into().unwrap());
        let p1 = u32::from(x < LOWER);
        let p2 = p1 + u32::from(y < LOWER);
        let p3 = p2 + u32::from(z < LOWER);
        a = refill(x, words, 0);
        b = refill(y, words, p1);
        c = refill(z, words, p2);
        d = refill(t, words, p3);
        pos -= 2 * (p3 + u32::from(t < LOWER)) as usize;
        if pos < 16 {
            return Err(BAD);
        }
        i += 4;
    }
    state = [a, b, c, d];
    while i < symbols.len() {
        let s = &mut state[i & 3];
        let (x, u) = step(*s, table, selectors[i]);
        symbols[i] = u;
        *s = x;
        if x < LOWER {
            if pos < 18 {
                return Err(BAD);
            }
            pos -= 2;
            *s = (x << 16) | u32::from(u16::from_le_bytes([data[pos], data[pos + 1]]));
        }
        i += 1;
    }
    check(pos == 16 && state == [LOWER; 4], "Invalid SplatReel final state")?;
    *body = tail;
    Ok(())
}
