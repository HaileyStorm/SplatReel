use alloc::vec;
use alloc::vec::Vec;

use crate::error::{check, Result};
use crate::wire::{put_u32, read_u32};

/// Precomputed exact 44-bit reciprocals `ceil(2^44 / w)` for `w in 1..=4096`.
///
/// After 12-bit rANS renormalization (`(x >> 20) < w`), `x < w * 2^20`, so:
/// - `u64::from(x) * RECIP_U64[w] < 2^64` (never overflows `u64`), and
/// - `((u64::from(x) * RECIP_U64[w]) >> 44) as u32 == x / w` with zero error
///   for all `w in 1..=4096` and all `x < (w << 20)`.
static RECIP_U64: [u64; 4097] = {
    let mut lut = [0u64; 4097];
    let mut w = 1usize;
    while w <= 4096 {
        lut[w] = (1u64 << 44).div_ceil(w as u64);
        w += 1;
    }
    lut
};

#[inline(always)]
fn rans_div(x: u32, width: u32) -> u32 {
    ((u64::from(x) * RECIP_U64[width as usize]) >> 44) as u32
}

/// Branchless single-load 4-lane backward 16-bit rANS refill.
///
/// Callers must guarantee `*pos >= 8` and `*pos <= src.len()`.
#[inline(always)]
fn refill4(src: &[u8], pos: &mut usize, s0: &mut u32, s1: &mut u32, s2: &mut u32, s3: &mut u32) {
    let p = *pos;
    let word = u64::from_le_bytes(src[p - 8..p].try_into().unwrap());
    let r0 = *s0 < paint::LOWER;
    let r1 = *s1 < paint::LOWER;
    let r2 = *s2 < paint::LOWER;
    let r3 = *s3 < paint::LOWER;
    let c1 = u32::from(r0);
    let c2 = c1 + u32::from(r1);
    let c3 = c2 + u32::from(r2);
    let w0 = (word >> 48) as u32;
    let w1 = ((word >> (48 - 16 * c1)) as u32) & 0xFFFF;
    let w2 = ((word >> (48 - 16 * c2)) as u32) & 0xFFFF;
    let w3 = ((word >> (48 - 16 * c3)) as u32) & 0xFFFF;
    *s0 = if r0 { (*s0 << 16) | w0 } else { *s0 };
    *s1 = if r1 { (*s1 << 16) | w1 } else { *s1 };
    *s2 = if r2 { (*s2 << 16) | w2 } else { *s2 };
    *s3 = if r3 { (*s3 << 16) | w3 } else { *s3 };
    *pos = p - 2 * (c3 + u32::from(r3)) as usize;
}

/// Branchless single-lane backward 16-bit rANS refill.
///
/// Callers must guarantee `*pos >= 2` and `*pos <= src.len()`.
#[inline(always)]
fn refill1(src: &[u8], pos: &mut usize, x: &mut u32) {
    let p = *pos;
    let extra = u32::from(u16::from_le_bytes([src[p - 2], src[p - 1]]));
    let refill = *x < paint::LOWER;
    *pos = p - 2 * usize::from(refill);
    *x = if refill { (*x << 16) | extra } else { *x };
}

/// Circular distance modulo 256.
#[inline]
pub const fn distance8(d: i32) -> u32 {
    let x = (d & 255) as u32;
    if x < 256 - x {
        x
    } else {
        256 - x
    }
}

/// WSP3 9-model, 4-state rANS codec for RGB paint planes.
pub mod paint {
    use super::*;

    pub const BITS: u32 = 12;
    pub const TOTAL: u32 = 1 << BITS;
    pub const LOWER: u32 = 65536;
    pub const MODELS: usize = 9;
    pub const HEADER_BYTES: usize = 2 * 256 * MODELS + 4 * 4;

    pub type Table = [u32; 256];

    #[inline]
    pub const fn band(x: u32) -> usize {
        (x > 2) as usize + (x > 8) as usize + (x > 25) as usize
    }

    #[inline]
    pub const fn model(k: usize, g: u8, r: u8) -> usize {
        if k == 0 {
            return 0;
        }
        let value = distance8(g as i32);
        if k == 1 {
            return 1 + band(value);
        }
        let r2 = distance8(r as i32) * 2;
        5 + band(if value > r2 { value } else { r2 })
    }

    /// Reserve one slot for each nonzero bin and distribute remaining slots by cumulative mass.
    pub fn normalize(table: &mut Table) {
        let mut used = 0u32;
        let mut n = 0u32;
        for &x in table.iter() {
            used += u32::from(x != 0);
            n += x;
        }
        if n == 0 {
            table[0] = TOTAL;
            return;
        }
        let mut end = 0u32;
        let mut cur = u64::from(n / 2);
        let rem = u64::from(TOTAL - used);
        let n64 = u64::from(n);
        for x in table.iter_mut() {
            if *x != 0 {
                cur += u64::from(*x) * rem;
                let next = (cur / n64) as u32;
                *x = 1 + next - end;
                end = next;
            }
        }
    }

    #[inline]
    pub fn append16(b: &mut Vec<u8>, v: u32) {
        b.push(v as u8);
        b.push((v >> 8) as u8);
    }

    pub fn encode(rgb: &[u8], n: usize) -> Vec<u8> {
        let green = &rgb[n..2 * n];
        let mut freq = vec![[0u32; 256]; MODELS];
        let mut base = vec![[0u32; 256]; MODELS];
        for i in 0..n {
            freq[0][green[i] as usize] += 1;
            freq[model(1, green[i], 0)][rgb[i] as usize] += 1;
            freq[model(2, green[i], rgb[i])][rgb[2 * n + i] as usize] += 1;
        }
        let mut result = Vec::with_capacity(HEADER_BYTES + 3 * n);
        for t in 0..MODELS {
            normalize(&mut freq[t]);
            let mut sum = 0u32;
            for j in 0..256 {
                append16(&mut result, freq[t][j]);
                base[t][j] = sum;
                sum += freq[t][j];
            }
        }
        let mut state = [LOWER; 4];
        for k in (0..3usize).rev() {
            let lane = match k {
                0 => &rgb[n..2 * n],
                1 => &rgb[0..n],
                _ => &rgb[2 * n..3 * n],
            };
            for i in (0..n).rev() {
                let context = model(k, green[i], rgb[i]);
                let symbol = lane[i] as usize;
                let width = freq[context][symbol];
                let x = &mut state[i & 3];
                if (*x >> (32 - BITS)) >= width {
                    append16(&mut result, *x);
                    *x >>= 16;
                }
                let q = rans_div(*x, width);
                *x = *x + q * (TOTAL - width) + base[context][symbol];
            }
        }
        for x in state {
            put_u32(&mut result, x);
        }
        result
    }

    pub fn decode(data: &[u8], rgb: &mut [u8], n: usize) -> Result<()> {
        decode_with_scratch(data, rgb, n, None)
    }

    /// Decode WSP3 9-model RGB paint planes reusing caller-provided LUT scratch (`>= 9 * 4096` `u32`s).
    pub fn decode_with_scratch(
        data: &[u8],
        rgb: &mut [u8],
        n: usize,
        scratch: Option<&mut Vec<u32>>,
    ) -> Result<()> {
        let mut bytes = data.len();
        check(
            n.checked_mul(3).is_some_and(|need| rgb.len() >= need),
            "Invalid paint output buffer",
        )?;
        check(
            bytes >= HEADER_BYTES && bytes.is_multiple_of(2),
            "Invalid paint size",
        )?;

        let need_lut = TOTAL as usize * MODELS;
        let mut local = Vec::new();
        let tables: &mut [u32] = match scratch {
            Some(buf) => {
                if buf.len() < need_lut {
                    buf.resize(need_lut, 0);
                }
                &mut buf[..need_lut]
            }
            None => {
                local.resize(need_lut, 0);
                &mut local[..need_lut]
            }
        };

        let mut det_sym = [None::<u8>; MODELS];
        let mut at = 0usize;
        for (t, det_slot) in det_sym.iter_mut().enumerate() {
            let mut sum = 0u32;
            let base_idx = t * TOTAL as usize;
            for j in 0..256u32 {
                let width = u32::from(data[at]) | (u32::from(data[at + 1]) << 8);
                at += 2;
                check(sum + width <= TOTAL, "Bad paint table")?;
                if width != 0 {
                    if width == TOTAL {
                        *det_slot = Some(j as u8);
                        // Skip filling model 0 when deterministic (fast-path fills green directly).
                        if t != 0 {
                            let entry = ((width - 1) << 20) | j;
                            tables[base_idx..base_idx + TOTAL as usize].fill(entry);
                        }
                    } else {
                        let entry = ((width - 1) << 20) | (sum << 8) | j;
                        tables[base_idx + sum as usize..base_idx + (sum + width) as usize]
                            .fill(entry);
                    }
                    sum += width;
                }
            }
            check(sum == TOTAL, "Incomplete paint table")?;
        }

        bytes -= 16;
        let mut state = [0u32; 4];
        for (j, s) in state.iter_mut().enumerate() {
            *s = read_u32(data, bytes + 4 * j);
            check(*s >= LOWER, "Bad paint state")?;
        }

        let table_ptr = tables.as_ptr();
        let [mut s0, mut s1, mut s2, mut s3] = state;

        // Decode green (k=0).
        if let Some(sym0) = det_sym[0] {
            rgb[n..2 * n].fill(sym0);
        } else {
            let mut i = 0usize;
            while i + 4 <= n {
                let r0 = s0 & (TOTAL - 1);
                let r1 = s1 & (TOTAL - 1);
                let r2 = s2 & (TOTAL - 1);
                let r3 = s3 & (TOTAL - 1);
                // SAFETY: `r0..r3 < 4096 <= tables.len()`.
                let e0 = unsafe { *table_ptr.add(r0 as usize) };
                let e1 = unsafe { *table_ptr.add(r1 as usize) };
                let e2 = unsafe { *table_ptr.add(r2 as usize) };
                let e3 = unsafe { *table_ptr.add(r3 as usize) };
                rgb[n + i] = e0 as u8;
                rgb[n + i + 1] = e1 as u8;
                rgb[n + i + 2] = e2 as u8;
                rgb[n + i + 3] = e3 as u8;
                s0 = ((e0 >> 20) + 1) * (s0 >> BITS) + r0 - ((e0 >> 8) & (TOTAL - 1));
                s1 = ((e1 >> 20) + 1) * (s1 >> BITS) + r1 - ((e1 >> 8) & (TOTAL - 1));
                s2 = ((e2 >> 20) + 1) * (s2 >> BITS) + r2 - ((e2 >> 8) & (TOTAL - 1));
                s3 = ((e3 >> 20) + 1) * (s3 >> BITS) + r3 - ((e3 >> 8) & (TOTAL - 1));
                refill4(data, &mut bytes, &mut s0, &mut s1, &mut s2, &mut s3);
                check(bytes >= at, "Truncated paint data")?;
                i += 4;
            }
            state = [s0, s1, s2, s3];
            while i < n {
                let x = &mut state[i & 3];
                let r = *x & (TOTAL - 1);
                let entry = tables[r as usize];
                rgb[n + i] = entry as u8;
                *x = ((entry >> 20) + 1) * (*x >> BITS) + r - ((entry >> 8) & (TOTAL - 1));
                refill1(data, &mut bytes, x);
                i += 1;
            }
            check(bytes >= at, "Truncated paint data")?;
            [s0, s1, s2, s3] = state;
        }

        // Decode red (k=1).
        {
            let mut i = 0usize;
            while i + 4 <= n {
                let c0 = model(1, rgb[n + i], 0);
                let c1 = model(1, rgb[n + i + 1], 0);
                let c2 = model(1, rgb[n + i + 2], 0);
                let c3 = model(1, rgb[n + i + 3], 0);
                let r0 = s0 & (TOTAL - 1);
                let r1 = s1 & (TOTAL - 1);
                let r2 = s2 & (TOTAL - 1);
                let r3 = s3 & (TOTAL - 1);
                // SAFETY: `c0..c3 in 1..=4 < MODELS` and `r0..r3 < 4096`.
                let e0 = unsafe { *table_ptr.add(c0 * TOTAL as usize + r0 as usize) };
                let e1 = unsafe { *table_ptr.add(c1 * TOTAL as usize + r1 as usize) };
                let e2 = unsafe { *table_ptr.add(c2 * TOTAL as usize + r2 as usize) };
                let e3 = unsafe { *table_ptr.add(c3 * TOTAL as usize + r3 as usize) };
                rgb[i] = e0 as u8;
                rgb[i + 1] = e1 as u8;
                rgb[i + 2] = e2 as u8;
                rgb[i + 3] = e3 as u8;
                s0 = ((e0 >> 20) + 1) * (s0 >> BITS) + r0 - ((e0 >> 8) & (TOTAL - 1));
                s1 = ((e1 >> 20) + 1) * (s1 >> BITS) + r1 - ((e1 >> 8) & (TOTAL - 1));
                s2 = ((e2 >> 20) + 1) * (s2 >> BITS) + r2 - ((e2 >> 8) & (TOTAL - 1));
                s3 = ((e3 >> 20) + 1) * (s3 >> BITS) + r3 - ((e3 >> 8) & (TOTAL - 1));
                refill4(data, &mut bytes, &mut s0, &mut s1, &mut s2, &mut s3);
                check(bytes >= at, "Truncated paint data")?;
                i += 4;
            }
            state = [s0, s1, s2, s3];
            while i < n {
                let ctx = model(1, rgb[n + i], 0);
                let x = &mut state[i & 3];
                let r = *x & (TOTAL - 1);
                let entry = tables[ctx * TOTAL as usize + r as usize];
                rgb[i] = entry as u8;
                *x = ((entry >> 20) + 1) * (*x >> BITS) + r - ((entry >> 8) & (TOTAL - 1));
                refill1(data, &mut bytes, x);
                i += 1;
            }
            check(bytes >= at, "Truncated paint data")?;
            [s0, s1, s2, s3] = state;
        }

        // Decode blue (k=2).
        {
            let mut i = 0usize;
            while i + 4 <= n {
                let c0 = model(2, rgb[n + i], rgb[i]);
                let c1 = model(2, rgb[n + i + 1], rgb[i + 1]);
                let c2 = model(2, rgb[n + i + 2], rgb[i + 2]);
                let c3 = model(2, rgb[n + i + 3], rgb[i + 3]);
                let r0 = s0 & (TOTAL - 1);
                let r1 = s1 & (TOTAL - 1);
                let r2 = s2 & (TOTAL - 1);
                let r3 = s3 & (TOTAL - 1);
                // SAFETY: `c0..c3 in 5..=8 < MODELS` and `r0..r3 < 4096`.
                let e0 = unsafe { *table_ptr.add(c0 * TOTAL as usize + r0 as usize) };
                let e1 = unsafe { *table_ptr.add(c1 * TOTAL as usize + r1 as usize) };
                let e2 = unsafe { *table_ptr.add(c2 * TOTAL as usize + r2 as usize) };
                let e3 = unsafe { *table_ptr.add(c3 * TOTAL as usize + r3 as usize) };
                rgb[2 * n + i] = e0 as u8;
                rgb[2 * n + i + 1] = e1 as u8;
                rgb[2 * n + i + 2] = e2 as u8;
                rgb[2 * n + i + 3] = e3 as u8;
                s0 = ((e0 >> 20) + 1) * (s0 >> BITS) + r0 - ((e0 >> 8) & (TOTAL - 1));
                s1 = ((e1 >> 20) + 1) * (s1 >> BITS) + r1 - ((e1 >> 8) & (TOTAL - 1));
                s2 = ((e2 >> 20) + 1) * (s2 >> BITS) + r2 - ((e2 >> 8) & (TOTAL - 1));
                s3 = ((e3 >> 20) + 1) * (s3 >> BITS) + r3 - ((e3 >> 8) & (TOTAL - 1));
                refill4(data, &mut bytes, &mut s0, &mut s1, &mut s2, &mut s3);
                check(bytes >= at, "Truncated paint data")?;
                i += 4;
            }
            state = [s0, s1, s2, s3];
            while i < n {
                let ctx = model(2, rgb[n + i], rgb[i]);
                let x = &mut state[i & 3];
                let r = *x & (TOTAL - 1);
                let entry = tables[ctx * TOTAL as usize + r as usize];
                rgb[2 * n + i] = entry as u8;
                *x = ((entry >> 20) + 1) * (*x >> BITS) + r - ((entry >> 8) & (TOTAL - 1));
                refill1(data, &mut bytes, x);
                i += 1;
            }
            check(bytes >= at, "Truncated paint data")?;
        }

        for x in state {
            check(x == LOWER, "Bad final paint state")?;
        }
        check(at == bytes, "Trailing paint data")?;
        Ok(())
    }
}

/// WSP4/5/6 41-model and 100-model 4-state rANS codec over 8 attribute lanes.
pub mod context {
    use super::paint::{append16, band, normalize, Table, BITS, LOWER, TOTAL};
    use super::*;

    pub const LANES: [usize; 8] = [3, 5, 7, 8, 9, 11, 10, 12];
    pub const RAW_LANES: [usize; 5] = [0, 1, 2, 4, 6];
    pub const BANKS: usize = 41;
    pub const MINIMUM: usize = 512 * BANKS + 16;
    pub const EXTENDED: usize = 100;
    pub const EXPANDED: usize = EXTENDED * 512 + 16;
    /// Maximum models owned by a single lane (`20` in `DETAIL` lanes 3 and 9 = 320 KiB L2 LUT).
    const MAX_LANE_MODELS: usize = 20;

    #[inline(always)]
    const fn lane_layout<const DETAIL: bool, const LANE: usize>() -> (usize, usize, usize) {
        if !DETAIL {
            match LANE {
                3 => (0, 5, 1),
                5 => (5, 5, 1),
                7 => (10, 4, 1),
                8 => (14, 4, 1),
                9 => (18, 10, 1),
                11 => (28, 5, 1),
                10 => (33, 4, 1),
                12 => (37, 4, 1),
                _ => unreachable!(),
            }
        } else {
            match LANE {
                3 => (0, 20, 2),
                5 => (20, 10, 1),
                7 => (30, 8, 2),
                8 => (38, 8, 2),
                9 => (46, 20, 2),
                11 => (66, 10, 2),
                10 => (76, 12, 3),
                12 => (88, 12, 3),
                _ => unreachable!(),
            }
        }
    }

    #[inline(always)]
    fn level(b: &[u8], i: usize, split: usize) -> usize {
        if i < split {
            (b[i] & 3) as usize
        } else {
            4
        }
    }

    #[inline(always)]
    fn model<const LANE: usize>(b: &[u8], i: usize, n: usize, split: usize) -> usize {
        let k = level(b, i, split);
        let z = b[5 * n + i];
        match LANE {
            3 => k,
            5 => 5 + k,
            7 => 10 + usize::from(z > 0) + usize::from(z > 3) + usize::from(z > 12),
            8 => 14 + 2 * usize::from(z > 2) + usize::from(b[7 * n + i] != 0),
            9 => 18 + 2 * k + usize::from(b[3 * n + i] != 0),
            11 => {
                if k == 4 {
                    28
                } else {
                    29 + 2 * usize::from(k > 0) + usize::from(b[3 * n + i] > 0)
                }
            }
            10 => 33 + band(distance8(b[11 * n + i] as i32)),
            12 => {
                let d11 = distance8(b[11 * n + i] as i32);
                let d10 = distance8(b[10 * n + i] as i32) * 2;
                37 + band(if d11 > d10 { d11 } else { d10 })
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn detail<const LANE: usize>(
        b: &[u8],
        i: usize,
        n: usize,
        split: usize,
        prior: u8,
    ) -> usize {
        let k = level(b, i, split);
        let value = model::<LANE>(b, i, n, split);
        match LANE {
            3 => 4 * k + 2 * usize::from(b[4 * n + i] == 254) + usize::from(prior != 0),
            5 => {
                20 + 2 * k
                    + usize::from(i > 0 && level(b, i - 1, split) == k && b[i] <= 3)
            }
            7 => 30 + 2 * (value - 10) + usize::from(prior != 0),
            8 => 38 + 2 * (value - 14) + usize::from(prior != 0),
            9 => 46 + 2 * (value - 18) + usize::from(prior != 0),
            11 => 66 + 2 * (value - 28) + usize::from(distance8(prior as i32) > 8),
            10 => {
                let d = distance8(prior as i32);
                76 + 3 * (value - 33) + usize::from(d > 2) + usize::from(d > 12)
            }
            12 => {
                let d = distance8(prior as i32);
                88 + 3 * (value - 37) + usize::from(d > 2) + usize::from(d > 12)
            }
            _ => unreachable!(),
        }
    }

    /// Monotone integer search frequency allocator used by WSP6 (`accelerate`).
    pub fn refine(scale: &mut Table) {
        let h = *scale;
        let n: u32 = h.iter().copied().sum();
        if n == 0 {
            scale[0] = TOTAL;
            return;
        }
        let n64 = u64::from(n);
        let slots = |value: u32, q: u32| -> u32 {
            if value != 0 {
                let v = ((u64::from(value) * u64::from(q) + n64 / 2) / n64) as u32;
                v.max(1)
            } else {
                0
            }
        };
        let mut left = 0u32;
        let mut right = TOTAL + 256;
        while left + 1 < right {
            let q = (left + right) / 2;
            let mut s = 0u32;
            for &x in &h {
                s += slots(x, q);
            }
            if s <= TOTAL {
                left = q;
            } else {
                right = q;
            }
        }
        let mut used = 0u32;
        for j in 0..h.len() {
            scale[j] = slots(h[j], left);
            used += scale[j];
        }
        while used < TOTAL {
            let mut best = 0usize;
            for j in 1..h.len() {
                if u64::from(h[j]) * u64::from(2 * scale[best] + 1)
                    > u64::from(h[best]) * u64::from(2 * scale[j] + 1)
                {
                    best = j;
                }
            }
            scale[best] += 1;
            used += 1;
        }
    }

    fn count_lane<const DETAIL: bool, const LANE: usize>(
        p: &[u8],
        n: usize,
        split: usize,
        freq: &mut [Table],
        models_out: &mut [u8],
    ) {
        for i in 0..n {
            let m = if DETAIL {
                let prior = if i > 0 { p[LANE * n + i - 1] } else { 0 };
                detail::<LANE>(p, i, n, split, prior)
            } else {
                model::<LANE>(p, i, n, split)
            };
            let mut v = p[LANE * n + i];
            if (LANE == 10 || LANE == 12) && p[11 * n + i] > 127 {
                v = v.wrapping_neg();
            }
            freq[m][v as usize] += 1;
            models_out[i] = m as u8;
        }
    }

    pub fn encode<const DETAIL: bool>(
        residual: &[u8],
        n: usize,
        split: usize,
        tune: bool,
    ) -> Vec<u8> {
        let count = if DETAIL { EXTENDED } else { BANKS };
        let mut freq = vec![[0u32; 256]; count];
        let mut base = vec![[0u32; 256]; count];
        let mut models = vec![0u8; 8 * n];

        count_lane::<DETAIL, 3>(residual, n, split, &mut freq, &mut models[0..n]);
        count_lane::<DETAIL, 5>(residual, n, split, &mut freq, &mut models[n..2 * n]);
        count_lane::<DETAIL, 7>(residual, n, split, &mut freq, &mut models[2 * n..3 * n]);
        count_lane::<DETAIL, 8>(residual, n, split, &mut freq, &mut models[3 * n..4 * n]);
        count_lane::<DETAIL, 9>(residual, n, split, &mut freq, &mut models[4 * n..5 * n]);
        count_lane::<DETAIL, 11>(residual, n, split, &mut freq, &mut models[5 * n..6 * n]);
        count_lane::<DETAIL, 10>(residual, n, split, &mut freq, &mut models[6 * n..7 * n]);
        count_lane::<DETAIL, 12>(residual, n, split, &mut freq, &mut models[7 * n..8 * n]);

        let mut result = Vec::with_capacity(count * 512 + 16 + 4 * n);
        for t in 0..count {
            if tune {
                refine(&mut freq[t]);
            } else {
                normalize(&mut freq[t]);
            }
            let mut sum = 0u32;
            for j in 0..256 {
                append16(&mut result, freq[t][j]);
                base[t][j] = sum;
                sum += freq[t][j];
            }
        }

        let mut state = [LOWER; 4];
        for plane in (0..8usize).rev() {
            let lane_id = LANES[plane];
            let data = &residual[lane_id * n..(lane_id + 1) * n];
            let which = &models[plane * n..(plane + 1) * n];
            let green = &residual[11 * n..12 * n];
            let flip_chroma = lane_id == 10 || lane_id == 12;
            for i in (0..n).rev() {
                let t = which[i] as usize;
                let mut sym = data[i];
                if flip_chroma && green[i] > 127 {
                    sym = sym.wrapping_neg();
                }
                let width = freq[t][sym as usize];
                let x = &mut state[i & 3];
                if (*x >> (32 - BITS)) >= width {
                    append16(&mut result, *x);
                    *x >>= 16;
                }
                let q = rans_div(*x, width);
                *x = *x + q * (TOTAL - width) + base[t][sym as usize];
            }
        }
        for x in state {
            put_u32(&mut result, x);
        }
        result
    }

    #[inline(always)]
    fn store_sym<const LANE: usize>(p: &mut [u8], n: usize, i: usize, sym: u8) {
        p[LANE * n + i] = if (LANE == 10 || LANE == 12) && p[11 * n + i] > 127 {
            sym.wrapping_neg()
        } else {
            sym
        };
    }

    fn build_lane_table(
        src: &[u8],
        base_model: usize,
        active_models: usize,
        stride: usize,
        table: &mut [u32],
    ) {
        if stride == 1 {
            for lm in 0..active_models {
                let hdr = &src[(base_model + lm) * 512..];
                let dst = &mut table[lm * TOTAL as usize..(lm + 1) * TOTAL as usize];
                let mut sum = 0u32;
                for j in 0..256u32 {
                    let off = 2 * j as usize;
                    let w = u32::from(hdr[off]) | (u32::from(hdr[off + 1]) << 8);
                    if w != 0 {
                        let entry = ((w - 1) << 20) | (sum << 8) | j;
                        dst[sum as usize..(sum + w) as usize].fill(entry);
                        sum += w;
                    }
                }
            }
        } else if stride == 2 {
            for g in (0..active_models).step_by(2) {
                let h0 = &src[(base_model + g) * 512..];
                let h1 = &src[(base_model + g + 1) * 512..];
                let dst = &mut table[g * TOTAL as usize..(g + 2) * TOTAL as usize];
                let (mut j0, mut rem0, mut s0, mut e0) = (0usize, 0usize, 0u32, 0u32);
                let (mut j1, mut rem1, mut s1, mut e1) = (0usize, 0usize, 0u32, 0u32);
                let mut pos = 0usize;
                while pos < TOTAL as usize {
                    while rem0 == 0 {
                        let w = usize::from(u16::from_le_bytes([h0[2 * j0], h0[2 * j0 + 1]]));
                        if w != 0 {
                            rem0 = w;
                            e0 = ((w as u32 - 1) << 20) | (s0 << 8) | (j0 as u32);
                            s0 += w as u32;
                        }
                        j0 += 1;
                    }
                    while rem1 == 0 {
                        let w = usize::from(u16::from_le_bytes([h1[2 * j1], h1[2 * j1 + 1]]));
                        if w != 0 {
                            rem1 = w;
                            e1 = ((w as u32 - 1) << 20) | (s1 << 8) | (j1 as u32);
                            s1 += w as u32;
                        }
                        j1 += 1;
                    }
                    let run = rem0.min(rem1);
                    for chunk in dst[2 * pos..2 * (pos + run)].chunks_exact_mut(2) {
                        chunk[0] = e0;
                        chunk[1] = e1;
                    }
                    rem0 -= run;
                    rem1 -= run;
                    pos += run;
                }
            }
        } else {
            for g in (0..active_models).step_by(3) {
                let h0 = &src[(base_model + g) * 512..];
                let h1 = &src[(base_model + g + 1) * 512..];
                let h2 = &src[(base_model + g + 2) * 512..];
                let dst = &mut table[g * TOTAL as usize..(g + 3) * TOTAL as usize];
                let (mut j0, mut rem0, mut s0, mut e0) = (0usize, 0usize, 0u32, 0u32);
                let (mut j1, mut rem1, mut s1, mut e1) = (0usize, 0usize, 0u32, 0u32);
                let (mut j2, mut rem2, mut s2, mut e2) = (0usize, 0usize, 0u32, 0u32);
                let mut pos = 0usize;
                while pos < TOTAL as usize {
                    while rem0 == 0 {
                        let w = usize::from(u16::from_le_bytes([h0[2 * j0], h0[2 * j0 + 1]]));
                        if w != 0 {
                            rem0 = w;
                            e0 = ((w as u32 - 1) << 20) | (s0 << 8) | (j0 as u32);
                            s0 += w as u32;
                        }
                        j0 += 1;
                    }
                    while rem1 == 0 {
                        let w = usize::from(u16::from_le_bytes([h1[2 * j1], h1[2 * j1 + 1]]));
                        if w != 0 {
                            rem1 = w;
                            e1 = ((w as u32 - 1) << 20) | (s1 << 8) | (j1 as u32);
                            s1 += w as u32;
                        }
                        j1 += 1;
                    }
                    while rem2 == 0 {
                        let w = usize::from(u16::from_le_bytes([h2[2 * j2], h2[2 * j2 + 1]]));
                        if w != 0 {
                            rem2 = w;
                            e2 = ((w as u32 - 1) << 20) | (s2 << 8) | (j2 as u32);
                            s2 += w as u32;
                        }
                        j2 += 1;
                    }
                    let run = rem0.min(rem1).min(rem2);
                    for chunk in dst[3 * pos..3 * (pos + run)].chunks_exact_mut(3) {
                        chunk[0] = e0;
                        chunk[1] = e1;
                        chunk[2] = e2;
                    }
                    rem0 -= run;
                    rem1 -= run;
                    rem2 -= run;
                    pos += run;
                }
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn decode_lane<const DETAIL: bool, const LANE: usize>(
        src: &[u8],
        at: usize,
        size: &mut usize,
        table: &mut [u32],
        blank: &[bool],
        p: &mut [u8],
        n: usize,
        split: usize,
        state: &mut [u32; 4],
    ) -> Result<()> {
        let (base_model, num_models, stride) = lane_layout::<DETAIL, LANE>();
        let lane_blank = &blank[base_model..base_model + num_models];

        // If every model in this lane is deterministic zero (freq[0] == 4096), skip table build & decode.
        if lane_blank.iter().all(|&b| b) {
            p[LANE * n..LANE * n + n].fill(0);
            return Ok(());
        }

        let mut stop = n;
        let mut active_models = num_models;
        if LANE == 3 || LANE == 9 {
            let tail_models = if DETAIL {
                4
            } else if LANE == 3 {
                1
            } else {
                2
            };
            let tail_start = num_models - tail_models;
            if lane_blank[tail_start..num_models].iter().all(|&b| b) {
                stop = split;
                p[LANE * n + stop..LANE * n + n].fill(0);
                active_models = tail_start;
            }
        }

        if stop == 0 {
            return Ok(());
        }

        build_lane_table(src, base_model, active_models, stride, table);
        assert!(table.len() >= active_models * TOTAL as usize);
        let table_ptr = table.as_ptr();

        // Separate independent (`!DETAIL` or `LANE == 5`) from `prior`-dependent `DETAIL` loops.
        if !DETAIL || LANE == 5 {
            let mut i = 0usize;
            let [mut s0, mut s1, mut s2, mut s3] = *state;
            while i + 4 <= stop {
                let m0 = if DETAIL {
                    detail::<LANE>(p, i, n, split, 0) - base_model
                } else {
                    model::<LANE>(p, i, n, split) - base_model
                };
                let m1 = if DETAIL {
                    detail::<LANE>(p, i + 1, n, split, 0) - base_model
                } else {
                    model::<LANE>(p, i + 1, n, split) - base_model
                };
                let m2 = if DETAIL {
                    detail::<LANE>(p, i + 2, n, split, 0) - base_model
                } else {
                    model::<LANE>(p, i + 2, n, split) - base_model
                };
                let m3 = if DETAIL {
                    detail::<LANE>(p, i + 3, n, split, 0) - base_model
                } else {
                    model::<LANE>(p, i + 3, n, split) - base_model
                };
                let r0 = s0 & (TOTAL - 1);
                let r1 = s1 & (TOTAL - 1);
                let r2 = s2 & (TOTAL - 1);
                let r3 = s3 & (TOTAL - 1);
                // SAFETY: `m0..m3 < active_models` (for `stop == split`, `k <= 3` never indexes
                // the skipped `k == 4` tail) and `r0..r3 < 4096`; `table.len() >= active_models * 4096`.
                let e0 = unsafe { *table_ptr.add(m0 * TOTAL as usize + r0 as usize) };
                let e1 = unsafe { *table_ptr.add(m1 * TOTAL as usize + r1 as usize) };
                let e2 = unsafe { *table_ptr.add(m2 * TOTAL as usize + r2 as usize) };
                let e3 = unsafe { *table_ptr.add(m3 * TOTAL as usize + r3 as usize) };
                store_sym::<LANE>(p, n, i, e0 as u8);
                store_sym::<LANE>(p, n, i + 1, e1 as u8);
                store_sym::<LANE>(p, n, i + 2, e2 as u8);
                store_sym::<LANE>(p, n, i + 3, e3 as u8);
                s0 = ((e0 >> 20) + 1) * (s0 >> BITS) + r0 - ((e0 >> 8) & (TOTAL - 1));
                s1 = ((e1 >> 20) + 1) * (s1 >> BITS) + r1 - ((e1 >> 8) & (TOTAL - 1));
                s2 = ((e2 >> 20) + 1) * (s2 >> BITS) + r2 - ((e2 >> 8) & (TOTAL - 1));
                s3 = ((e3 >> 20) + 1) * (s3 >> BITS) + r3 - ((e3 >> 8) & (TOTAL - 1));
                refill4(src, size, &mut s0, &mut s1, &mut s2, &mut s3);
                check(*size >= at, "Truncated context data")?;
                i += 4;
            }
            *state = [s0, s1, s2, s3];
            while i < stop {
                let m = if DETAIL {
                    detail::<LANE>(p, i, n, split, 0) - base_model
                } else {
                    model::<LANE>(p, i, n, split) - base_model
                };
                let x = &mut state[i & 3];
                let r = *x & (TOTAL - 1);
                // SAFETY: `m < active_models` and `r < 4096`.
                let e = unsafe { *table_ptr.add(m * TOTAL as usize + r as usize) };
                store_sym::<LANE>(p, n, i, e as u8);
                *x = ((e >> 20) + 1) * (*x >> BITS) + r - ((e >> 8) & (TOTAL - 1));
                refill1(src, size, x);
                i += 1;
            }
            check(*size >= at, "Truncated context data")?;
            return Ok(());
        }

        // `DETAIL` mode with `prior`-dependent interleaved stride-2 / stride-3 LUT.
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        fn step_detail<const LANE: usize>(
            table_ptr: *const u32,
            base_model: usize,
            stride: usize,
            p: &mut [u8],
            n: usize,
            split: usize,
            i: usize,
            prior: &mut u8,
            x: &mut u32,
        ) {
            let m = detail::<LANE>(p, i, n, split, 0) - base_model;
            let r = *x & (TOTAL - 1);
            let slot = m * TOTAL as usize + (r as usize) * stride;
            // SAFETY: `m` is aligned to `stride` (2 or 3) and `m + stride <= active_models`,
            // so `slot + stride <= active_models * 4096 <= table.len()`.
            // `read_volatile` keeps speculative parallel cache-line loads ahead of `prior`.
            let a = unsafe { core::ptr::read_volatile(table_ptr.add(slot)) };
            let b = unsafe { core::ptr::read_volatile(table_ptr.add(slot + 1)) };
            let entry = if LANE == 10 || LANE == 12 {
                let c = unsafe { core::ptr::read_volatile(table_ptr.add(slot + 2)) };
                let d = *prior;
                if d.wrapping_add(2) <= 4 {
                    a
                } else if d.wrapping_add(12) <= 24 {
                    b
                } else {
                    c
                }
            } else if LANE == 11 {
                if (*prior).wrapping_add(8) > 16 {
                    b
                } else {
                    a
                }
            } else if *prior != 0 {
                b
            } else {
                a
            };
            let sym = entry as u8;
            *prior = sym;
            store_sym::<LANE>(p, n, i, sym);
            *x = ((entry >> 20) + 1) * (*x >> BITS) + r - ((entry >> 8) & (TOTAL - 1));
        }

        let mut prior = 0u8;
        let mut i = 0usize;
        let [mut s0, mut s1, mut s2, mut s3] = *state;
        while i + 4 <= stop {
            step_detail::<LANE>(table_ptr, base_model, stride, p, n, split, i, &mut prior, &mut s0);
            step_detail::<LANE>(
                table_ptr,
                base_model,
                stride,
                p,
                n,
                split,
                i + 1,
                &mut prior,
                &mut s1,
            );
            step_detail::<LANE>(
                table_ptr,
                base_model,
                stride,
                p,
                n,
                split,
                i + 2,
                &mut prior,
                &mut s2,
            );
            step_detail::<LANE>(
                table_ptr,
                base_model,
                stride,
                p,
                n,
                split,
                i + 3,
                &mut prior,
                &mut s3,
            );
            refill4(src, size, &mut s0, &mut s1, &mut s2, &mut s3);
            check(*size >= at, "Truncated context data")?;
            i += 4;
        }
        *state = [s0, s1, s2, s3];
        while i < stop {
            step_detail::<LANE>(
                table_ptr,
                base_model,
                stride,
                p,
                n,
                split,
                i,
                &mut prior,
                &mut state[i & 3],
            );
            refill1(src, size, &mut state[i & 3]);
            i += 1;
        }
        check(*size >= at, "Truncated context data")?;
        Ok(())
    }

    pub fn decode<const DETAIL: bool>(
        src: &[u8],
        p: &mut [u8],
        n: usize,
        split: usize,
        scratch: Option<&mut Vec<u32>>,
    ) -> Result<()> {
        check(
            split <= n && n.checked_mul(13).is_some_and(|need| p.len() >= need),
            "Bad context buffer",
        )?;
        let count = if DETAIL { EXTENDED } else { BANKS };
        let min_bytes = count * 512 + 16;
        let max_bytes = n
            .checked_mul(16)
            .and_then(|v| min_bytes.checked_add(v))
            .ok_or(crate::Error::Invalid("Bad context length"))?;
        let mut size = src.len();
        check(
            size >= min_bytes && size <= max_bytes && (size & 1) == 0,
            "Bad context length",
        )?;

        // Validate all frequency tables up front and detect deterministic zero models.
        let mut blank = [false; EXTENDED];
        let mut at = 0usize;
        for blank_slot in blank.iter_mut().take(count) {
            let mut sum = 0u32;
            for j in 0..256u32 {
                let width = u32::from(src[at]) | (u32::from(src[at + 1]) << 8);
                at += 2;
                check(sum + width <= TOTAL, "Bad context frequency")?;
                if j == 0 && width == TOTAL {
                    *blank_slot = true;
                }
                sum += width;
            }
            check(sum == TOTAL, "Incomplete context table")?;
        }

        size -= 16;
        let mut state = [0u32; 4];
        for (j, s) in state.iter_mut().enumerate() {
            *s = read_u32(src, size + 4 * j);
            check(*s >= LOWER, "Bad initial context state")?;
        }

        // Compact lane-local L2-resident scratch (max 10 models = 160 KiB for !DETAIL,
        // max 20 models = 320 KiB for DETAIL, vs 1.64 MiB previously).
        let max_models = if DETAIL { MAX_LANE_MODELS } else { 10 };
        let need_table = TOTAL as usize * max_models;
        let mut local = Vec::new();
        let table: &mut [u32] = match scratch {
            Some(buf) => {
                if buf.len() < need_table {
                    buf.resize(need_table, 0);
                }
                &mut buf[..need_table]
            }
            None => {
                local.resize(need_table, 0);
                &mut local[..need_table]
            }
        };

        decode_lane::<DETAIL, 3>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 5>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 7>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 8>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 9>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 11>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 10>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;
        decode_lane::<DETAIL, 12>(src, at, &mut size, table, &blank, p, n, split, &mut state)?;

        check(size == at, "Trailing context data")?;
        for x in state {
            check(x == LOWER, "Bad final context state")?;
        }
        Ok(())
    }
}

/// WSP6 1,136-model, 8-state static binary rANS tree coder.
pub mod batch {
    use super::paint::{append16, BITS, LOWER, TOTAL};
    use super::*;

    /// Total binary decision models (`816 + 4*32 + 7*4 + 3 + 160 + 1`).
    pub const DECISIONS: usize = 1136;
    const CUT_BYTES: usize = DECISIONS * 2;
    const STATE_BYTES: usize = 8 * 4;

    pub struct BatchEncoder {
        tokens: Vec<u16>,
    }

    impl BatchEncoder {
        pub fn new() -> Self {
            Self { tokens: Vec::new() }
        }

        #[inline(always)]
        pub fn bit(&mut self, index: usize, v: bool) -> bool {
            self.tokens.push((index * 2 + usize::from(v)) as u16);
            v
        }

        pub fn finish(self) -> Vec<u8> {
            let mut freq = vec![0u32; 2 * DECISIONS];
            for &tok in &self.tokens {
                freq[tok as usize] += 1;
            }
            let mut cut = vec![0u16; DECISIONS];
            let mut data = Vec::with_capacity(CUT_BYTES + self.tokens.len() / 4 + STATE_BYTES);
            for j in 0..DECISIONS {
                let b = freq[2 * j];
                let a = freq[2 * j + 1];
                let c = if a == 0 {
                    0u32
                } else if b == 0 {
                    TOTAL
                } else {
                    let sum = u64::from(a) + u64::from(b);
                    let scaled = ((u64::from(a) * u64::from(TOTAL) + sum / 2) / sum) as u32;
                    scaled.clamp(1, TOTAL - 1)
                };
                cut[j] = c as u16;
                append16(&mut data, c);
            }
            let mut state = [LOWER; 8];
            for (i, &tok) in self.tokens.iter().enumerate().rev() {
                let p = u32::from(cut[(tok >> 1) as usize]);
                let v = (tok & 1) != 0;
                let width = if v { p } else { TOTAL - p };
                let x = &mut state[i & 7];
                if (*x >> (32 - BITS)) >= width {
                    append16(&mut data, *x);
                    *x >>= 16;
                }
                let q = rans_div(*x, width);
                *x = *x + q * (TOTAL - width) + if v { 0 } else { p };
            }
            for x in state {
                put_u32(&mut data, x);
            }
            data
        }
    }

    impl Default for BatchEncoder {
        fn default() -> Self {
            Self::new()
        }
    }

    pub struct BatchDecoder<'a> {
        state: [u32; 8],
        cut: [u16; DECISIONS],
        src: &'a [u8],
        pos: usize,
        cursor: usize,
        failed: bool,
    }

    impl<'a> BatchDecoder<'a> {
        pub fn new(src: &'a [u8]) -> Result<Self> {
            check(
                src.len() >= CUT_BYTES + STATE_BYTES && (src.len() & 1) == 0,
                "Short batch",
            )?;
            let mut cut = [0u16; DECISIONS];
            for (j, slot) in cut.iter_mut().enumerate() {
                let c = u16::from_le_bytes([src[2 * j], src[2 * j + 1]]);
                check(u32::from(c) <= TOTAL, "Bad split frequency")?;
                *slot = c;
            }
            let pos = src.len() - STATE_BYTES;
            let mut state = [0u32; 8];
            for (j, s) in state.iter_mut().enumerate() {
                let v = read_u32(src, pos + 4 * j);
                check(v >= LOWER, "Bad batch state")?;
                *s = v;
            }
            Ok(Self {
                state,
                cut,
                src,
                pos,
                cursor: 0,
                failed: false,
            })
        }

        #[inline(always)]
        pub fn bit(&mut self, index: usize) -> Result<bool> {
            if self.failed {
                return Err(crate::Error::Invalid("Short batch"));
            }
            check(index < DECISIONS, "Bad split model")?;
            let w = u32::from(self.cut[index]);
            let lane = self.cursor & 7;
            self.cursor = self.cursor.wrapping_add(1);
            // Deterministic splits advance the lane cursor without touching state or refill.
            if (w & (TOTAL - 1)) == 0 {
                return Ok(w != 0);
            }
            let x = &mut self.state[lane];
            let r = *x & (TOTAL - 1);
            let yes = r < w;
            *x = (*x >> BITS) * (if yes { w } else { TOTAL - w }) + r - if yes { 0 } else { w };
            let peek = u32::from(u16::from_le_bytes([
                self.src[self.pos - 2],
                self.src[self.pos - 1],
            ]));
            let refill = *x < LOWER;
            self.pos -= 2 * usize::from(refill);
            if self.pos < CUT_BYTES {
                self.failed = true;
                return Err(crate::Error::Invalid("Short batch"));
            }
            *x = if refill { (*x << 16) | peek } else { *x };
            Ok(yes)
        }

        pub fn finish(self) -> Result<()> {
            check(!self.failed && self.pos == CUT_BYTES, "Long batch")?;
            for x in self.state {
                check(x == LOWER, "Bad batch tail")?;
            }
            Ok(())
        }
    }
}
