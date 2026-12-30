use alloc::vec;
use alloc::vec::Vec;

use crate::codec::FrameEncoder;
use crate::error::{check, Result};
use crate::wire::{put_u32, read_u32, set_u32};

/// WSP2 Transform 0: 32-bit word-plane bit-exact trial for the first 6 words of 32B records.
fn word_trial<E: FrameEncoder>(
    input: &[u8],
    base: &[u8],
    lanes: &[u8],
    z: &mut E,
    level: i32,
) -> Result<Vec<u8>> {
    let n = input.len() / 32;
    let mut word_planes = vec![0u8; 4 * n];
    let mut choice = lanes.to_vec();
    let mut modes = 0u32;

    for k in 0..6usize {
        let start = 8 + n * 4 * k;
        let first = read_u32(input, 4 * k);
        let mut j = 1usize;
        while j < n && read_u32(input, j * 32 + 4 * k) == first {
            j += 1;
        }
        if j == n {
            continue;
        }
        let mut best = z.price(&lanes[start..start + n * 4], 1)?;
        let mut selected = 0u32;
        let max_m = if base.is_empty() { 4u32 } else { 8u32 };
        for m in 1..max_m {
            let mut last = [0u32; 3];
            let mut at = k * 4;
            for i in 0..n {
                let mut v = read_u32(input, at);
                if (m & 4) != 0 && at < base.len() {
                    v = v.wrapping_sub(read_u32(base, at));
                }
                for slot in last.iter_mut().take((m & 3) as usize) {
                    let x = v;
                    v = v.wrapping_sub(*slot);
                    *slot = x;
                }
                for l in 0..4usize {
                    word_planes[i + l * n] = (v >> (8 * l)) as u8;
                }
                at += 32;
            }
            let price = z.price(&word_planes, 1)?;
            if price < best {
                best = price;
                selected = m;
                choice[start..start + word_planes.len()].copy_from_slice(&word_planes);
            }
        }
        if selected != 0 {
            let keep = !(15u32 << (k * 4));
            let p_mask = read_u32(&choice, 0) & keep;
            let t_mask = (read_u32(&choice, 4) & keep)
                | if (selected & 4) != 0 { !keep } else { 0 };
            set_u32(&mut choice, 0, p_mask);
            set_u32(&mut choice, 4, t_mask);
            modes |= selected << (k * 4);
        }
    }

    if modes == 0 || (!base.is_empty() && read_u32(&choice, 4) == 0) {
        return Ok(Vec::new());
    }
    put_u32(&mut choice, modes);
    z.compress(&choice, level)
}

/// WSP2 Transform 0 encoder: byte-plane shuffle/delta + optional 32-bit word predictor.
pub fn encode_ordered<E: FrameEncoder>(
    input: &[u8],
    base: &[u8],
    w: usize,
    z: &mut E,
    level: i32,
) -> Result<Vec<u8>> {
    check(w == 16 || w == 32, "Record width")?;
    check(input.len().is_multiple_of(w), "Invalid ordered input")?;
    let n = input.len() / w;
    let mut a = vec![0u8; n];
    let mut b = vec![0u8; n];
    let mut c = vec![0u8; n];
    let mut d = vec![0u8; n];
    let mut buf = vec![0u8; 8 + input.len()];
    let mut predict = 0u32;
    let mut temporal = 0u32;

    for l in 0..w {
        let mut last = 0u8;
        let mut prev = 0u8;
        let mut j = l;
        for i in 0..n {
            let cur = input[j];
            a[i] = cur;
            b[i] = cur.wrapping_sub(last);
            last = cur;
            let base_byte = if j < base.len() { base[j] } else { 0 };
            let diff_t = cur.wrapping_sub(base_byte);
            c[i] = diff_t;
            d[i] = diff_t.wrapping_sub(prev);
            prev = diff_t;
            j += w;
        }
        let candidates: [&[u8]; 4] = [&a, &b, &c, &d];
        let mut best = 0usize;
        let mut cost = n + 1000;
        let limit = if base.is_empty() { 2 } else { 4 };
        for (k, cand) in candidates.iter().enumerate().take(limit) {
            let size = z.price(cand, 1)?;
            if size < cost {
                best = k;
                cost = size;
            }
        }
        if (best & 1) != 0 {
            predict |= 1u32 << l;
        }
        if (best & 2) != 0 {
            temporal |= 1u32 << l;
        }
        buf[8 + l * n..8 + (l + 1) * n].copy_from_slice(candidates[best]);
    }
    set_u32(&mut buf, 0, predict);
    set_u32(&mut buf, 4, temporal);
    let plain = if !base.is_empty() && temporal == 0 {
        Vec::new()
    } else {
        z.compress(&buf, level)?
    };
    if w == 32 && n >= 32 && level >= 3 {
        let alt = word_trial(input, base, &buf, z, level)?;
        if !alt.is_empty() && (plain.is_empty() || alt.len() < plain.len()) {
            return Ok(alt);
        }
    }
    Ok(plain)
}

/// WSP2 Transform 0 decoder.
pub fn undo_ordered(data: &[u8], base: &[u8], out: &mut Vec<u8>, w: usize) -> Result<()> {
    check(w == 16 || w == 32, "Record width")?;
    check(data.len() >= 8, "Ordered size")?;
    let n = (data.len() - 8) / w;
    check(
        data.len() == 8 + n * w || (w == 32 && data.len() == 12 + n * w),
        "Ordered size",
    )?;
    let modes = if data.len() == 12 + n * w {
        read_u32(data, 8 + n * w)
    } else {
        0
    };
    check((modes & 0xff88_8888) == 0, "Unknown word predictor")?;
    let predict = read_u32(data, 0);
    let temporal = read_u32(data, 4);
    check(
        (temporal != 0) == (!base.is_empty()) && (w == 32 || ((predict | temporal) >> 16) == 0),
        "Invalid ordered mode",
    )?;
    out.resize(n * w, 0);

    let mut l = 0usize;
    while l < w {
        let mode = (modes >> ((l / 4) * 4)) & 7;
        if mode != 0 {
            let expected_t = if (mode & 4) != 0 { 15u32 } else { 0u32 };
            check(
                l.is_multiple_of(4)
                    && (predict & (15u32 << l)) == 0
                    && ((temporal >> l) & 15) == expected_t,
                "Inconsistent word masks",
            )?;
            let mut last = [0u32; 3];
            let start = 8 + n * l;
            let mut j = l;
            for i in 0..n {
                let mut v = 0u32;
                for b in 0..4usize {
                    v |= u32::from(data[start + i + b * n]) << (8 * b);
                }
                for b in (0..(mode & 3) as usize).rev() {
                    v = v.wrapping_add(last[b]);
                    last[b] = v;
                }
                if (mode & 4) != 0 && j < base.len() {
                    v = v.wrapping_add(read_u32(base, j));
                }
                set_u32(out, j, v);
                j += w;
            }
            l += 4;
            continue;
        }
        let diff = ((predict >> l) & 1) != 0;
        let is_ref = ((temporal >> l) & 1) != 0;
        let mut val = 0u8;
        let plane = &data[8 + l * n..8 + (l + 1) * n];
        let mut j = l;
        for &byte in plane {
            val = byte.wrapping_add(if diff { val } else { 0 });
            let base_byte = if is_ref && j < base.len() { base[j] } else { 0 };
            out[j] = val.wrapping_add(base_byte);
            j += w;
        }
        l += 1;
    }
    Ok(())
}
