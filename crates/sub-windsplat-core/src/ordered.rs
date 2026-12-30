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
    check(
        base.is_empty() || base.len().is_multiple_of(4),
        "Invalid ordered base",
    )?;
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn decode_scalar_range(
    planes: &[u8],
    base: &[u8],
    out: &mut [u8],
    w: usize,
    n: usize,
    predict: u32,
    temporal: u32,
    carry: &mut [u8; 32],
    start: usize,
    stop: usize,
) {
    if start >= stop {
        return;
    }
    for l in 0..w {
        let diff = ((predict >> l) & 1) != 0;
        let is_ref = ((temporal >> l) & 1) != 0;
        let mut val = carry[l];
        let plane = &planes[l * n + start..l * n + stop];
        let mut j = start * w + l;
        for &byte in plane {
            val = byte.wrapping_add(if diff { val } else { 0 });
            let base_byte = if is_ref && j < base.len() { base[j] } else { 0 };
            out[j] = val.wrapping_add(base_byte);
            j += w;
        }
        carry[l] = val;
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    any(feature = "std", target_feature = "avx2", target_feature = "sse2")
))]
mod simd_x86 {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn prefix_sum_32(mut v: __m256i, carry: &mut u8) -> __m256i {
        // Wrapping byte prefix sum within each 128-bit half.
        v = _mm256_add_epi8(v, _mm256_slli_si256::<1>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<2>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<8>(v));
        // Propagate low-128 byte 15 into all 16 bytes of high-128.
        let lo_last = _mm256_shuffle_epi8(v, _mm256_set1_epi8(15));
        let cross = _mm256_permute2x128_si256::<0x08>(lo_last, lo_last);
        v = _mm256_add_epi8(v, cross);
        v = _mm256_add_epi8(v, _mm256_set1_epi8(*carry as i8));
        let hi = _mm256_extracti128_si256::<1>(v);
        *carry = (_mm_extract_epi16::<7>(hi) >> 8) as u8;
        v
    }

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_16x32_in_lane(r: &[__m256i; 16]) -> [__m256i; 16] {
        let mut a = [_mm256_setzero_si256(); 16];
        for k in 0..8 {
            a[k] = _mm256_unpacklo_epi8(r[2 * k], r[2 * k + 1]);
            a[8 + k] = _mm256_unpackhi_epi8(r[2 * k], r[2 * k + 1]);
        }
        let mut b = [_mm256_setzero_si256(); 16];
        for half in [0usize, 8] {
            for m in 0..4 {
                b[half + m] = _mm256_unpacklo_epi16(a[half + 2 * m], a[half + 2 * m + 1]);
                b[half + 4 + m] = _mm256_unpackhi_epi16(a[half + 2 * m], a[half + 2 * m + 1]);
            }
        }
        let mut c = [_mm256_setzero_si256(); 16];
        for q in [0usize, 4, 8, 12] {
            for m in 0..2 {
                c[q + m] = _mm256_unpacklo_epi32(b[q + 2 * m], b[q + 2 * m + 1]);
                c[q + 2 + m] = _mm256_unpackhi_epi32(b[q + 2 * m], b[q + 2 * m + 1]);
            }
        }
        let mut out = [_mm256_setzero_si256(); 16];
        for g in (0..16).step_by(2) {
            out[g] = _mm256_unpacklo_epi64(c[g], c[g + 1]);
            out[g + 1] = _mm256_unpackhi_epi64(c[g], c[g + 1]);
        }
        out
    }

    #[cfg(any(feature = "std", target_feature = "avx2"))]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_blocks_avx2(
        planes: &[u8],
        base: &[u8],
        out: &mut [u8],
        w: usize,
        n: usize,
        predict: u32,
        temporal: u32,
        has_base: bool,
        carry: &mut [u8; 32],
        start: usize,
        stop: usize,
    ) -> usize {
        let p_ptr = planes.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let b_ptr = base.as_ptr();

        let mut mask_bytes = [0u8; 32];
        for (l, slot) in mask_bytes.iter_mut().enumerate().take(w) {
            if ((temporal >> l) & 1) != 0 {
                *slot = 0xFF;
            }
        }

        let mut i = start;
        if w == 16 {
            let tmask = _mm_loadu_si128(mask_bytes.as_ptr().cast::<__m128i>());
            while i + 32 <= stop {
                let mut rows = [_mm256_setzero_si256(); 16];
                for (l, row) in rows.iter_mut().enumerate() {
                    let mut v = _mm256_loadu_si256(p_ptr.add(l * n + i).cast::<__m256i>());
                    if ((predict >> l) & 1) != 0 {
                        v = prefix_sum_32(v, &mut carry[l]);
                    }
                    *row = v;
                }
                let tr = transpose_16x32_in_lane(&rows);
                if has_base {
                    for (k, &v) in tr.iter().enumerate() {
                        let lo = _mm256_castsi256_si128(v);
                        let hi = _mm256_extracti128_si256::<1>(v);
                        let off_lo = (i + k) * 16;
                        let off_hi = (i + 16 + k) * 16;
                        let blo = _mm_and_si128(_mm_loadu_si128(b_ptr.add(off_lo).cast()), tmask);
                        let bhi = _mm_and_si128(_mm_loadu_si128(b_ptr.add(off_hi).cast()), tmask);
                        _mm_storeu_si128(o_ptr.add(off_lo).cast(), _mm_add_epi8(lo, blo));
                        _mm_storeu_si128(o_ptr.add(off_hi).cast(), _mm_add_epi8(hi, bhi));
                    }
                } else {
                    for (k, &v) in tr.iter().enumerate() {
                        let lo = _mm256_castsi256_si128(v);
                        let hi = _mm256_extracti128_si256::<1>(v);
                        _mm_storeu_si128(o_ptr.add((i + k) * 16).cast(), lo);
                        _mm_storeu_si128(o_ptr.add((i + 16 + k) * 16).cast(), hi);
                    }
                }
                i += 32;
            }
        } else {
            let tmask = _mm256_loadu_si256(mask_bytes.as_ptr().cast::<__m256i>());
            while i + 32 <= stop {
                let mut rows_lo = [_mm256_setzero_si256(); 16];
                for (l, row) in rows_lo.iter_mut().enumerate() {
                    let mut v = _mm256_loadu_si256(p_ptr.add(l * n + i).cast::<__m256i>());
                    if ((predict >> l) & 1) != 0 {
                        v = prefix_sum_32(v, &mut carry[l]);
                    }
                    *row = v;
                }
                let tr_lo = transpose_16x32_in_lane(&rows_lo);

                let mut rows_hi = [_mm256_setzero_si256(); 16];
                for (l, row) in rows_hi.iter_mut().enumerate() {
                    let lane = l + 16;
                    let mut v = _mm256_loadu_si256(p_ptr.add(lane * n + i).cast::<__m256i>());
                    if ((predict >> lane) & 1) != 0 {
                        v = prefix_sum_32(v, &mut carry[lane]);
                    }
                    *row = v;
                }
                let tr_hi = transpose_16x32_in_lane(&rows_hi);

                if has_base {
                    for k in 0..16 {
                        let rec_a = _mm256_permute2x128_si256::<0x20>(tr_lo[k], tr_hi[k]);
                        let rec_b = _mm256_permute2x128_si256::<0x31>(tr_lo[k], tr_hi[k]);
                        let off_a = (i + k) * 32;
                        let off_b = (i + 16 + k) * 32;
                        let ba = _mm256_and_si256(_mm256_loadu_si256(b_ptr.add(off_a).cast()), tmask);
                        let bb = _mm256_and_si256(_mm256_loadu_si256(b_ptr.add(off_b).cast()), tmask);
                        _mm256_storeu_si256(o_ptr.add(off_a).cast(), _mm256_add_epi8(rec_a, ba));
                        _mm256_storeu_si256(o_ptr.add(off_b).cast(), _mm256_add_epi8(rec_b, bb));
                    }
                } else {
                    for k in 0..16 {
                        let rec_a = _mm256_permute2x128_si256::<0x20>(tr_lo[k], tr_hi[k]);
                        let rec_b = _mm256_permute2x128_si256::<0x31>(tr_lo[k], tr_hi[k]);
                        _mm256_storeu_si256(o_ptr.add((i + k) * 32).cast(), rec_a);
                        _mm256_storeu_si256(o_ptr.add((i + 16 + k) * 32).cast(), rec_b);
                    }
                }
                i += 32;
            }
        }
        i
    }

    #[cfg(target_feature = "sse2")]
    #[inline]
    unsafe fn prefix_sum_16(mut v: __m128i, carry: &mut u8) -> __m128i {
        v = _mm_add_epi8(v, _mm_slli_si128::<1>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<2>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
        v = _mm_add_epi8(v, _mm_set1_epi8(*carry as i8));
        *carry = (_mm_extract_epi16::<7>(v) >> 8) as u8;
        v
    }

    #[cfg(target_feature = "sse2")]
    #[inline]
    unsafe fn transpose_16x16(r: &[__m128i; 16]) -> [__m128i; 16] {
        let mut a = [_mm_setzero_si128(); 16];
        for k in 0..8 {
            a[k] = _mm_unpacklo_epi8(r[2 * k], r[2 * k + 1]);
            a[8 + k] = _mm_unpackhi_epi8(r[2 * k], r[2 * k + 1]);
        }
        let mut b = [_mm_setzero_si128(); 16];
        for half in [0usize, 8] {
            for m in 0..4 {
                b[half + m] = _mm_unpacklo_epi16(a[half + 2 * m], a[half + 2 * m + 1]);
                b[half + 4 + m] = _mm_unpackhi_epi16(a[half + 2 * m], a[half + 2 * m + 1]);
            }
        }
        let mut c = [_mm_setzero_si128(); 16];
        for q in [0usize, 4, 8, 12] {
            for m in 0..2 {
                c[q + m] = _mm_unpacklo_epi32(b[q + 2 * m], b[q + 2 * m + 1]);
                c[q + 2 + m] = _mm_unpackhi_epi32(b[q + 2 * m], b[q + 2 * m + 1]);
            }
        }
        let mut out = [_mm_setzero_si128(); 16];
        for g in (0..16).step_by(2) {
            out[g] = _mm_unpacklo_epi64(c[g], c[g + 1]);
            out[g + 1] = _mm_unpackhi_epi64(c[g], c[g + 1]);
        }
        out
    }

    #[cfg(target_feature = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_blocks_sse2(
        planes: &[u8],
        base: &[u8],
        out: &mut [u8],
        w: usize,
        n: usize,
        predict: u32,
        temporal: u32,
        has_base: bool,
        carry: &mut [u8; 32],
        start: usize,
        stop: usize,
    ) -> usize {
        let p_ptr = planes.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let b_ptr = base.as_ptr();

        let mut mask_bytes = [0u8; 32];
        for (l, slot) in mask_bytes.iter_mut().enumerate().take(w) {
            if ((temporal >> l) & 1) != 0 {
                *slot = 0xFF;
            }
        }
        let tmask_lo = _mm_loadu_si128(mask_bytes.as_ptr().cast::<__m128i>());
        let tmask_hi = _mm_loadu_si128(mask_bytes.as_ptr().add(16).cast::<__m128i>());

        let mut i = start;
        while i + 16 <= stop {
            let mut rows_lo = [_mm_setzero_si128(); 16];
            for (l, row) in rows_lo.iter_mut().enumerate() {
                let mut v = _mm_loadu_si128(p_ptr.add(l * n + i).cast::<__m128i>());
                if ((predict >> l) & 1) != 0 {
                    v = prefix_sum_16(v, &mut carry[l]);
                }
                *row = v;
            }
            let tr_lo = transpose_16x16(&rows_lo);

            if w == 16 {
                if has_base {
                    for (k, &v) in tr_lo.iter().enumerate() {
                        let off = (i + k) * 16;
                        let bv = _mm_and_si128(_mm_loadu_si128(b_ptr.add(off).cast()), tmask_lo);
                        _mm_storeu_si128(o_ptr.add(off).cast(), _mm_add_epi8(v, bv));
                    }
                } else {
                    for (k, &v) in tr_lo.iter().enumerate() {
                        _mm_storeu_si128(o_ptr.add((i + k) * 16).cast(), v);
                    }
                }
            } else {
                let mut rows_hi = [_mm_setzero_si128(); 16];
                for (l, row) in rows_hi.iter_mut().enumerate() {
                    let lane = l + 16;
                    let mut v = _mm_loadu_si128(p_ptr.add(lane * n + i).cast::<__m128i>());
                    if ((predict >> lane) & 1) != 0 {
                        v = prefix_sum_16(v, &mut carry[lane]);
                    }
                    *row = v;
                }
                let tr_hi = transpose_16x16(&rows_hi);
                if has_base {
                    for k in 0..16 {
                        let off = (i + k) * 32;
                        let b0 = _mm_and_si128(_mm_loadu_si128(b_ptr.add(off).cast()), tmask_lo);
                        let b1 = _mm_and_si128(
                            _mm_loadu_si128(b_ptr.add(off + 16).cast()),
                            tmask_hi,
                        );
                        _mm_storeu_si128(o_ptr.add(off).cast(), _mm_add_epi8(tr_lo[k], b0));
                        _mm_storeu_si128(o_ptr.add(off + 16).cast(), _mm_add_epi8(tr_hi[k], b1));
                    }
                } else {
                    for k in 0..16 {
                        let off = (i + k) * 32;
                        _mm_storeu_si128(o_ptr.add(off).cast(), tr_lo[k]);
                        _mm_storeu_si128(o_ptr.add(off + 16).cast(), tr_hi[k]);
                    }
                }
            }
            i += 16;
        }
        i
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod simd_neon {
    use core::arch::aarch64::*;

    #[inline]
    unsafe fn prefix_sum_16(mut v: uint8x16_t, carry: &mut u8) -> uint8x16_t {
        let z = vdupq_n_u8(0);
        v = vaddq_u8(v, vextq_u8::<15>(z, v));
        v = vaddq_u8(v, vextq_u8::<14>(z, v));
        v = vaddq_u8(v, vextq_u8::<12>(z, v));
        v = vaddq_u8(v, vextq_u8::<8>(z, v));
        v = vaddq_u8(v, vdupq_n_u8(*carry));
        *carry = vgetq_lane_u8::<15>(v);
        v
    }

    #[inline]
    unsafe fn transpose_16x16(r: &[uint8x16_t; 16]) -> [uint8x16_t; 16] {
        let z = vdupq_n_u8(0);
        let mut a = [z; 16];
        for k in 0..8 {
            a[k] = vzip1q_u8(r[2 * k], r[2 * k + 1]);
            a[8 + k] = vzip2q_u8(r[2 * k], r[2 * k + 1]);
        }
        let mut b = [z; 16];
        for half in [0usize, 8] {
            for m in 0..4 {
                let x = vreinterpretq_u16_u8(a[half + 2 * m]);
                let y = vreinterpretq_u16_u8(a[half + 2 * m + 1]);
                b[half + m] = vreinterpretq_u8_u16(vzip1q_u16(x, y));
                b[half + 4 + m] = vreinterpretq_u8_u16(vzip2q_u16(x, y));
            }
        }
        let mut c = [z; 16];
        for q in [0usize, 4, 8, 12] {
            for m in 0..2 {
                let x = vreinterpretq_u32_u8(b[q + 2 * m]);
                let y = vreinterpretq_u32_u8(b[q + 2 * m + 1]);
                c[q + m] = vreinterpretq_u8_u32(vzip1q_u32(x, y));
                c[q + 2 + m] = vreinterpretq_u8_u32(vzip2q_u32(x, y));
            }
        }
        let mut out = [z; 16];
        for g in (0..16).step_by(2) {
            let x = vreinterpretq_u64_u8(c[g]);
            let y = vreinterpretq_u64_u8(c[g + 1]);
            out[g] = vreinterpretq_u8_u64(vzip1q_u64(x, y));
            out[g + 1] = vreinterpretq_u8_u64(vzip2q_u64(x, y));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_blocks_neon(
        planes: &[u8],
        base: &[u8],
        out: &mut [u8],
        w: usize,
        n: usize,
        predict: u32,
        temporal: u32,
        has_base: bool,
        carry: &mut [u8; 32],
        start: usize,
        stop: usize,
    ) -> usize {
        let p_ptr = planes.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let b_ptr = base.as_ptr();

        let mut mask_bytes = [0u8; 32];
        for (l, slot) in mask_bytes.iter_mut().enumerate().take(w) {
            if ((temporal >> l) & 1) != 0 {
                *slot = 0xFF;
            }
        }
        let tmask_lo = vld1q_u8(mask_bytes.as_ptr());
        let tmask_hi = vld1q_u8(mask_bytes.as_ptr().add(16));

        let mut i = start;
        while i + 16 <= stop {
            let z = vdupq_n_u8(0);
            let mut rows_lo = [z; 16];
            for (l, row) in rows_lo.iter_mut().enumerate() {
                let mut v = vld1q_u8(p_ptr.add(l * n + i));
                if ((predict >> l) & 1) != 0 {
                    v = prefix_sum_16(v, &mut carry[l]);
                }
                *row = v;
            }
            let tr_lo = transpose_16x16(&rows_lo);
            if w == 16 {
                if has_base {
                    for (k, &v) in tr_lo.iter().enumerate() {
                        let off = (i + k) * 16;
                        let bv = vandq_u8(vld1q_u8(b_ptr.add(off)), tmask_lo);
                        vst1q_u8(o_ptr.add(off), vaddq_u8(v, bv));
                    }
                } else {
                    for (k, &v) in tr_lo.iter().enumerate() {
                        vst1q_u8(o_ptr.add((i + k) * 16), v);
                    }
                }
            } else {
                let mut rows_hi = [z; 16];
                for (l, row) in rows_hi.iter_mut().enumerate() {
                    let lane = l + 16;
                    let mut v = vld1q_u8(p_ptr.add(lane * n + i));
                    if ((predict >> lane) & 1) != 0 {
                        v = prefix_sum_16(v, &mut carry[lane]);
                    }
                    *row = v;
                }
                let tr_hi = transpose_16x16(&rows_hi);
                if has_base {
                    for k in 0..16 {
                        let off = (i + k) * 32;
                        let b0 = vandq_u8(vld1q_u8(b_ptr.add(off)), tmask_lo);
                        let b1 = vandq_u8(vld1q_u8(b_ptr.add(off + 16)), tmask_hi);
                        vst1q_u8(o_ptr.add(off), vaddq_u8(tr_lo[k], b0));
                        vst1q_u8(o_ptr.add(off + 16), vaddq_u8(tr_hi[k], b1));
                    }
                } else {
                    for k in 0..16 {
                        let off = (i + k) * 32;
                        vst1q_u8(o_ptr.add(off), tr_lo[k]);
                        vst1q_u8(o_ptr.add(off + 16), tr_hi[k]);
                    }
                }
            }
            i += 16;
        }
        i
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd_wasm {
    use core::arch::wasm32::*;

    #[inline]
    fn prefix_sum_16(mut v: v128, carry: &mut u8) -> v128 {
        let z = u8x16_splat(0);
        v = u8x16_add(
            v,
            u8x16_shuffle::<16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14>(v, z),
        );
        v = u8x16_add(
            v,
            u8x16_shuffle::<16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13>(v, z),
        );
        v = u8x16_add(
            v,
            u8x16_shuffle::<16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11>(v, z),
        );
        v = u8x16_add(
            v,
            u8x16_shuffle::<16, 16, 16, 16, 16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7>(v, z),
        );
        v = u8x16_add(v, u8x16_splat(*carry));
        *carry = u8x16_extract_lane::<15>(v);
        v
    }

    #[inline]
    fn transpose_16x16(r: &[v128; 16]) -> [v128; 16] {
        let z = u8x16_splat(0);
        let mut a = [z; 16];
        for k in 0..8 {
            a[k] = u8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
                r[2 * k],
                r[2 * k + 1],
            );
            a[8 + k] =
                u8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    r[2 * k],
                    r[2 * k + 1],
                );
        }
        let mut b = [z; 16];
        for half in [0usize, 8] {
            for m in 0..4 {
                b[half + m] = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(
                    a[half + 2 * m],
                    a[half + 2 * m + 1],
                );
                b[half + 4 + m] = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(
                    a[half + 2 * m],
                    a[half + 2 * m + 1],
                );
            }
        }
        let mut c = [z; 16];
        for q in [0usize, 4, 8, 12] {
            for m in 0..2 {
                c[q + m] = u32x4_shuffle::<0, 4, 1, 5>(b[q + 2 * m], b[q + 2 * m + 1]);
                c[q + 2 + m] = u32x4_shuffle::<2, 6, 3, 7>(b[q + 2 * m], b[q + 2 * m + 1]);
            }
        }
        let mut out = [z; 16];
        for g in (0..16).step_by(2) {
            out[g] = u64x2_shuffle::<0, 2>(c[g], c[g + 1]);
            out[g + 1] = u64x2_shuffle::<1, 3>(c[g], c[g + 1]);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_blocks_wasm(
        planes: &[u8],
        base: &[u8],
        out: &mut [u8],
        w: usize,
        n: usize,
        predict: u32,
        temporal: u32,
        has_base: bool,
        carry: &mut [u8; 32],
        start: usize,
        stop: usize,
    ) -> usize {
        let p_ptr = planes.as_ptr();
        let o_ptr = out.as_mut_ptr();
        let b_ptr = base.as_ptr();

        let mut mask_bytes = [0u8; 32];
        for (l, slot) in mask_bytes.iter_mut().enumerate().take(w) {
            if ((temporal >> l) & 1) != 0 {
                *slot = 0xFF;
            }
        }
        let tmask_lo = v128_load(mask_bytes.as_ptr().cast::<v128>());
        let tmask_hi = v128_load(mask_bytes.as_ptr().add(16).cast::<v128>());

        let mut i = start;
        while i + 16 <= stop {
            let z = u8x16_splat(0);
            let mut rows_lo = [z; 16];
            for (l, row) in rows_lo.iter_mut().enumerate() {
                let mut v = v128_load(p_ptr.add(l * n + i).cast::<v128>());
                if ((predict >> l) & 1) != 0 {
                    v = prefix_sum_16(v, &mut carry[l]);
                }
                *row = v;
            }
            let tr_lo = transpose_16x16(&rows_lo);
            if w == 16 {
                if has_base {
                    for (k, &v) in tr_lo.iter().enumerate() {
                        let off = (i + k) * 16;
                        let bv = v128_and(v128_load(b_ptr.add(off).cast::<v128>()), tmask_lo);
                        v128_store(o_ptr.add(off).cast::<v128>(), u8x16_add(v, bv));
                    }
                } else {
                    for (k, &v) in tr_lo.iter().enumerate() {
                        v128_store(o_ptr.add((i + k) * 16).cast::<v128>(), v);
                    }
                }
            } else {
                let mut rows_hi = [z; 16];
                for (l, row) in rows_hi.iter_mut().enumerate() {
                    let lane = l + 16;
                    let mut v = v128_load(p_ptr.add(lane * n + i).cast::<v128>());
                    if ((predict >> lane) & 1) != 0 {
                        v = prefix_sum_16(v, &mut carry[lane]);
                    }
                    *row = v;
                }
                let tr_hi = transpose_16x16(&rows_hi);
                if has_base {
                    for k in 0..16 {
                        let off = (i + k) * 32;
                        let b0 = v128_and(v128_load(b_ptr.add(off).cast::<v128>()), tmask_lo);
                        let b1 =
                            v128_and(v128_load(b_ptr.add(off + 16).cast::<v128>()), tmask_hi);
                        v128_store(o_ptr.add(off).cast::<v128>(), u8x16_add(tr_lo[k], b0));
                        v128_store(
                            o_ptr.add(off + 16).cast::<v128>(),
                            u8x16_add(tr_hi[k], b1),
                        );
                    }
                } else {
                    for k in 0..16 {
                        let off = (i + k) * 32;
                        v128_store(o_ptr.add(off).cast::<v128>(), tr_lo[k]);
                        v128_store(o_ptr.add(off + 16).cast::<v128>(), tr_hi[k]);
                    }
                }
            }
            i += 16;
        }
        i
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_byte_range(
    planes: &[u8],
    base: &[u8],
    out: &mut [u8],
    w: usize,
    n: usize,
    predict: u32,
    temporal: u32,
    has_base: bool,
    carry: &mut [u8; 32],
    start: usize,
    stop: usize,
) {
    #[allow(unused_mut)]
    let mut i = start;
    if stop.saturating_sub(i) >= 16 {
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            any(feature = "std", target_feature = "avx2", target_feature = "sse2")
        ))]
        {
            #[cfg(target_feature = "avx2")]
            if stop - i >= 32 {
                // SAFETY: `planes.len() >= w * n`, `out.len() >= stop * w`, and when `has_base`
                // is true `base.len() >= stop * w`; AVX2 is enabled at compile time.
                i = unsafe {
                    simd_x86::decode_blocks_avx2(
                        planes, base, out, w, n, predict, temporal, has_base, carry, i, stop,
                    )
                };
            }
            #[cfg(all(feature = "std", not(target_feature = "avx2")))]
            if stop - i >= 32 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: Runtime check confirmed AVX2; slice bounds validated by caller.
                i = unsafe {
                    simd_x86::decode_blocks_avx2(
                        planes, base, out, w, n, predict, temporal, has_base, carry, i, stop,
                    )
                };
            }
            #[cfg(target_feature = "sse2")]
            if stop - i >= 16 {
                // SAFETY: SSE2 enabled at compile time; slice bounds validated by caller.
                i = unsafe {
                    simd_x86::decode_blocks_sse2(
                        planes, base, out, w, n, predict, temporal, has_base, carry, i, stop,
                    )
                };
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            // SAFETY: NEON enabled at compile time; slice bounds validated by caller.
            i = unsafe {
                simd_neon::decode_blocks_neon(
                    planes, base, out, w, n, predict, temporal, has_base, carry, i, stop,
                )
            };
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            // SAFETY: WASM simd128 enabled at compile time; slice bounds validated by caller.
            i = unsafe {
                simd_wasm::decode_blocks_wasm(
                    planes, base, out, w, n, predict, temporal, has_base, carry, i, stop,
                )
            };
        }
    }
    decode_scalar_range(
        planes,
        base,
        out,
        w,
        n,
        predict,
        if has_base { temporal } else { 0 },
        carry,
        i,
        stop,
    );
}

/// WSP2 Transform 0 decoder.
pub fn undo_ordered(data: &[u8], base: &[u8], out: &mut Vec<u8>, w: usize) -> Result<()> {
    check(w == 16 || w == 32, "Record width")?;
    check(data.len() >= 8, "Ordered size")?;
    check(
        base.is_empty() || base.len().is_multiple_of(4),
        "Invalid ordered base",
    )?;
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

    let mut word_lane_mask = 0u32;
    if modes != 0 {
        for g in 0..6usize {
            let mode = (modes >> (g * 4)) & 7;
            if mode != 0 {
                let l = g * 4;
                let expected_t = if (mode & 4) != 0 { 15u32 } else { 0u32 };
                check(
                    (predict & (15u32 << l)) == 0 && ((temporal >> l) & 15) == expected_t,
                    "Inconsistent word masks",
                )?;
                word_lane_mask |= 15u32 << l;
            }
        }
    }

    out.resize(n * w, 0);
    if n == 0 {
        return Ok(());
    }

    let planes = &data[8..8 + n * w];
    let temporal_eff = temporal & !word_lane_mask;
    let mut carry = [0u8; 32];

    if temporal_eff == 0 {
        decode_byte_range(planes, base, out, w, n, predict, 0, false, &mut carry, 0, n);
    } else {
        let base_full = (base.len() / w).min(n);
        if base_full > 0 {
            decode_byte_range(
                planes,
                base,
                out,
                w,
                n,
                predict,
                temporal_eff,
                true,
                &mut carry,
                0,
                base_full,
            );
        }
        let base_cover = base.len().div_ceil(w).min(n);
        if base_cover > base_full {
            decode_scalar_range(
                planes,
                base,
                out,
                w,
                n,
                predict,
                temporal_eff,
                &mut carry,
                base_full,
                base_cover,
            );
        }
        if base_cover < n {
            decode_byte_range(
                planes,
                base,
                out,
                w,
                n,
                predict,
                0,
                false,
                &mut carry,
                base_cover,
                n,
            );
        }
    }

    if modes != 0 {
        for g in 0..6usize {
            let mode = (modes >> (g * 4)) & 7;
            if mode == 0 {
                continue;
            }
            let l = g * 4;
            let mut last = [0u32; 3];
            let start = 8 + n * l;
            let mut j = l;
            let order = (mode & 3) as usize;
            let use_base = (mode & 4) != 0;
            for i in 0..n {
                let mut v = u32::from(data[start + i])
                    | (u32::from(data[start + i + n]) << 8)
                    | (u32::from(data[start + i + 2 * n]) << 16)
                    | (u32::from(data[start + i + 3 * n]) << 24);
                for b in (0..order).rev() {
                    v = v.wrapping_add(last[b]);
                    last[b] = v;
                }
                if use_base && j < base.len() {
                    v = v.wrapping_add(read_u32(base, j));
                }
                set_u32(out, j, v);
                j += w;
            }
        }
    }

    Ok(())
}
