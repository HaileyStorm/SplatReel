//! Piecewise affine *displacement* prediction for index-stable motion.
//! One independent anchor suffices. Each block uses identity, a reused
//! transform, or a new f32 3x5 matrix. The estimate only predicts a word;
//! signed modular corrections carry every bit, including signed zero and NaNs.
//!
//! Payload in one Zstd frame: u32 lane mask, one descriptor per block,
//! then n bytes per set bit. Lanes 0..12 store little-endian zigzag XYZ
//! corrections, 12..32 are material byte differences from the anchor.
//! Descriptor low bits 0/1/2 select identity, previous model or new model;
//! bit 2 allows the narrow inverse when all corrections fit in one byte.
//! A new model stores 3 rows of (X,Y,Z,bias), then 3 ordinal slopes, all
//! little-endian f32. Its origin remains the first point in its source
//! block even when reused. Ordinals restart at zero for each block.
use crate::error::{check, Error, Result};
use crate::{FrameDecoder, FrameEncoder, ZstdCodec};
use alloc::vec;
use alloc::vec::Vec;

const BLOCK: usize = 64;
const W: usize = 32;
const BAD: &str = "Invalid motion packet";
type Point = [f64; 3];

fn word(data: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(data[p..p + 4].try_into().unwrap())
}
fn xyz(r: &[u8]) -> Point {
    core::array::from_fn(|k| f64::from(f32::from_bits(word(r, k * 4))))
}
fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[derive(Clone, Copy)]
struct Motion {
    origin: Point,
    drift: Point,
    rows: [[f64; 4]; 3],
}

impl Motion {
    fn store(self, header: &mut Vec<u8>) {
        header.push(2);
        for x in self.rows.into_iter().flatten().chain(self.drift) {
            header.extend_from_slice(&(x as f32).to_le_bytes());
        }
    }

    #[inline(always)]
    fn predict(&self, base: &[u8], i: usize) -> [u32; 3] {
        let x = xyz(base);
        if !x.iter().all(|v| v.is_finite()) {
            return core::array::from_fn(|k| word(base, k * 4));
        }
        let d = sub(x, self.origin);
        core::array::from_fn(|k| {
            let [a, b, c, t] = self.rows[k];
            ((x[k] + (t + dot([a, b, c], d) + self.drift[k] * f64::from(i as u32))) as f32)
                .to_bits()
        })
    }

    // Centering before the solve handles geometry far from the origin.
    // Ridge regularization leaves underdetermined components close to
    // zero *motion* (not zero position) on planar or collinear patches.
    fn fit<const DRIFT: bool>(src: &[u8], base: &[u8]) -> Option<Self> {
        let origin = xyz(base);
        if !origin.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut sum = [0.; 7];
        let mut cov = [[0.; 7]; 4];
        let mut count = 0.;
        for (r, b) in src.chunks_exact(W).zip(base.chunks_exact(W)) {
            let point = xyz(b);
            let [x, y, z] = sub(point, origin);
            let [u, v, w] = sub(xyz(r), point);
            // A fourth coordinate models drift along a strand even when its
            // embedding is folded or the displacement is not globally affine.
            let ordinal = if DRIFT { count } else { 0. };
            let values = [x, y, z, ordinal, u, v, w];
            for (s, q) in sum.iter_mut().zip(values) {
                *s += q;
            }
            for (row, a) in cov.iter_mut().zip([x, y, z, ordinal]) {
                for (s, q) in row.iter_mut().zip(values) {
                    *s += a * q;
                }
            }
            count += 1.;
        }
        for v in &mut sum {
            *v /= count;
        }
        for (row, m) in cov.iter_mut().zip(sum) {
            for (v, x) in row.iter_mut().zip(sum) {
                *v -= count * m * x;
            }
        }
        for (k, row) in cov.iter_mut().enumerate() {
            row[k] += (row[k] * 1e-9).max(1e-100);
        }
        // Solve all three outputs together with the same elimination.
        for k in 0..4 {
            let inv = 1. / cov[k][k];
            for x in &mut cov[k] {
                *x *= inv;
            }
            let pivot = cov[k];
            for (i, row) in cov.iter_mut().enumerate() {
                if i != k {
                    let scale = row[k];
                    for (x, y) in row.iter_mut().zip(pivot) {
                        *x -= scale * y;
                    }
                }
            }
        }
        let mut rows = [[0.; 4]; 3];
        let mut drift = [0.; 3];
        for (k, r) in rows.iter_mut().enumerate() {
            let [a, b, c, d] = cov.map(|row| row[k + 4]);
            drift[k] = f64::from(d as f32);
            if !drift[k].is_finite() {
                return None;
            }
            let t = sum[k + 4] - dot([a, b, c], [sum[0], sum[1], sum[2]]) - sum[3] * d;
            *r = [a, b, c, t].map(|x| f64::from(x as f32));
            if !r.iter().all(|x| x.is_finite()) {
                return None;
            }
        }
        Some(Self {
            origin,
            rows,
            drift,
        })
    }
}

#[inline]
fn residual(r: &[u8], b: &[u8], model: Option<Motion>, i: usize) -> [u32; 3] {
    let pred = match model {
        Some(m) => m.predict(b, i),
        None => core::array::from_fn(|k| word(b, k * 4)),
    };
    core::array::from_fn(|k| {
        let d = word(r, 4 * k).wrapping_sub(pred[k]);
        (d << 1) ^ ((d as i32 >> 31) as u32)
    })
}

fn plan(
    src: &[u8],
    base: &[u8],
    prev: &mut Option<Motion>,
    header: &mut Vec<u8>,
) -> Option<Motion> {
    let n = src.len() / W;
    // Estimate residual length on one quarter of the points. Charge the
    // same fraction of the model's wire cost before accepting a new fit.
    let price = |m: Option<Motion>| {
        src.chunks_exact(W)
            .zip(base.chunks_exact(W))
            .enumerate()
            .step_by(4)
            .map(|(i, (r, b))| {
                residual(r, b, m, i)
                    .into_iter()
                    .map(|v| 32 - v.leading_zeros())
                    .sum::<u32>()
            })
            .sum::<u32>()
    };
    let mut cost = price(None);
    let mut use_prev = false;
    if cost > 0 && prev.is_some() {
        let p = price(*prev);
        if p < cost {
            cost = p;
            use_prev = true;
        }
    }
    if n >= 8 && cost > 15 * 32 / 4 {
        if let Some(m) = Motion::fit::<true>(src, base) {
            if price(Some(m)) + 15 * 32 / 4 < cost {
                m.store(header);
                *prev = Some(m);
                return *prev;
            }
        }
    }
    header.push(u8::from(use_prev));
    if use_prev {
        *prev
    } else {
        None
    }
}

pub(super) fn encode<const COHERENT: bool>(
    input: &[u8],
    base: &[u8],
    z: &mut ZstdCodec,
) -> Result<Vec<u8>> {
    let n = input.len() / W;
    if !(BLOCK..=crate::MAX_RECORDS as usize).contains(&n)
        || n * W != input.len()
        || base.len() != input.len()
    {
        return Ok(Vec::new());
    }
    // Refuse unrelated point sets before allocating a frame's scratch.
    let same = (0..64)
        .map(|i| {
            let p = i * n / 64 * W;
            (12..W).filter(|&k| input[p + k] == base[p + k]).count()
        })
        .sum::<usize>();
    if !COHERENT && same < 64 * 6 {
        return Ok(Vec::new());
    }
    // A registered head can turn as a whole. Fit one displacement
    // transform over the entire frame, without ordinal drift (ordinals
    // restart per block), and signal ordinary model reuse thereafter.
    let global = if COHERENT {
        let Some(model) = Motion::fit::<false>(input, base) else {
            return Ok(Vec::new());
        };
        Some(model)
    } else {
        None
    };
    let mut header = vec![0; 4];
    let mut planes = vec![0; 12 * n];
    let mut active = [0u8; W];
    let mut prev = None;
    for (idx, (src, anchor)) in input
        .chunks(BLOCK * W)
        .zip(base.chunks(BLOCK * W))
        .enumerate()
    {
        let tag = header.len();
        let mut all = 0u32;
        let model = if let Some(model) = global {
            if idx == 0 {
                model.store(&mut header);
            } else {
                header.push(1);
            }
            Some(model)
        } else {
            plan(src, anchor, &mut prev, &mut header)
        };
        for (i, (r, b)) in src.chunks_exact(W).zip(anchor.chunks_exact(W)).enumerate() {
            for (k, d) in residual(r, b, model, i).into_iter().enumerate() {
                all |= d;
                for (j, v) in d.to_le_bytes().into_iter().enumerate() {
                    let lane = 4 * k + j;
                    planes[lane * n + idx * BLOCK + i] = v;
                    active[lane] |= v;
                }
            }
            for k in 12..W {
                active[k] |= r[k] ^ b[k];
            }
        }
        if all <= 255 {
            header[tag] |= 4
        }
    }
    let mut mask = 0u32;
    for (k, &v) in active.iter().enumerate() {
        if v == 0 {
            continue;
        }
        mask |= 1 << k;
        if k < 12 {
            header.extend_from_slice(&planes[n * k..n * (k + 1)]);
        } else {
            header.extend(
                input
                    .chunks_exact(W)
                    .zip(base.chunks_exact(W))
                    .map(|(a, b)| a[k].wrapping_sub(b[k])),
            );
        }
    }
    header[..4].copy_from_slice(&mask.to_le_bytes());
    z.compress(&header, 1)
}

fn take<'a>(s: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, tail) = s.split_at_checked(n).ok_or(Error::Invalid(BAD))?;
    *s = tail;
    Ok(head)
}

pub(super) fn decode(
    packet: &[u8],
    base: &[u8],
    n: usize,
    z: &mut ZstdCodec,
    out: &mut Vec<u8>,
) -> Result<()> {
    check(
        (BLOCK..=crate::MAX_RECORDS as usize).contains(&n) && base.len() == n * W,
        BAD,
    )?;
    let len = z.frame_content_size(packet)?;
    check(
        len >= 4 && len <= (4 + n.div_ceil(BLOCK) * 61 + n * W) as u64,
        BAD,
    )?;
    let raw = z.inflate(packet, len as usize)?;
    let mask = word(raw, 0);
    let mut head = &raw[4..];
    let bytes = n * mask.count_ones() as usize;
    let end = head.len().checked_sub(bytes).ok_or(Error::Invalid(BAD))?;
    let mut data = &head[end..];
    head = &head[..end];
    let zeros = vec![0; n];
    let mut xyz_planes = [zeros.as_slice(); 12];
    for (k, lane) in xyz_planes.iter_mut().enumerate() {
        if mask & (1 << k) != 0 {
            *lane = take(&mut data, n)?;
        }
    }
    out.resize(n * W, 0);
    let mut prev = None;
    if mask & 0xfff == 0 && head.len() == n.div_ceil(BLOCK) && head.iter().all(|&x| x == 4) {
        out.copy_from_slice(base);
        head = &[];
    } else {
        for (idx, (dst, anchor)) in out
            .chunks_mut(BLOCK * W)
            .zip(base.chunks(BLOCK * W))
            .enumerate()
        {
            let tag = take(&mut head, 1)?[0];
            let model = match tag & !4 {
                0 => None,
                1 => Some(prev.ok_or(Error::Invalid(BAD))?),
                2 => {
                    let origin = xyz(anchor);
                    let mut m = Motion {
                        origin,
                        rows: [[0.; 4]; 3],
                        drift: [0.; 3],
                    };
                    check(origin.iter().all(|x| x.is_finite()), BAD)?;
                    for x in m.rows.iter_mut().flatten().chain(m.drift.iter_mut()) {
                        *x = f64::from(f32::from_le_bytes(take(&mut head, 4)?.try_into().unwrap()));
                        check(x.is_finite(), BAD)?;
                    }
                    prev = Some(m);
                    prev
                }
                _ => return Err(Error::Invalid(BAD)),
            };
            let start = idx * BLOCK;
            let end = start + dst.len() / W;
            let lanes = xyz_planes.map(|p| &p[start..end]);
            match model.as_ref() {
                Some(m) if tag & 4 != 0 => {
                    reconstruct::<true>(dst, anchor, &lanes, |b, i| m.predict(b, i))
                }
                Some(m) => reconstruct::<false>(dst, anchor, &lanes, |b, i| m.predict(b, i)),
                None => reconstruct::<false>(dst, anchor, &lanes, |b, _| {
                    [word(b, 0), word(b, 4), word(b, 8)]
                }),
            }
        }
    }
    check(head.is_empty(), BAD)?;
    let mut attr = mask & 0xffff_f000;
    // A changed scale or orientation typically spans several adjacent
    // planes. Apply whole words while the destination rows are still hot.
    while attr != 0 {
        let k = attr.trailing_zeros() as usize;
        if (attr >> k).trailing_ones() >= 4 {
            let p = take(&mut data, 4 * n)?;
            for (i, row) in out.chunks_exact_mut(W).enumerate() {
                for j in 0..4 {
                    row[k + j] = row[k + j].wrapping_add(p[j * n + i]);
                }
            }
            attr &= !(15 << k);
        } else {
            attr &= attr - 1;
            for (r, &d) in out.chunks_exact_mut(W).zip(take(&mut data, n)?) {
                r[k] = r[k].wrapping_add(d)
            }
        }
    }
    Ok(())
}

#[inline]
fn reconstruct<const NARROW: bool>(
    dst: &mut [u8],
    base: &[u8],
    p: &[&[u8]; 12],
    pred: impl Fn(&[u8], usize) -> [u32; 3],
) {
    for (i, (r, b)) in dst
        .chunks_exact_mut(W)
        .zip(base.chunks_exact(W))
        .enumerate()
    {
        let [x, y, z] = pred(b, i);
        let fix = |k: usize, t: u32| {
            let u = if NARROW {
                u32::from(p[k][i])
            } else {
                u32::from_le_bytes([p[k][i], p[k + 1][i], p[k + 2][i], p[k + 3][i]])
            };
            t.wrapping_add((u >> 1) ^ 0u32.wrapping_sub(u & 1))
                .to_le_bytes()
        };
        r[0..4].copy_from_slice(&fix(0, x));
        r[4..8].copy_from_slice(&fix(4, y));
        r[8..12].copy_from_slice(&fix(8, z));
        r[12..].copy_from_slice(&b[12..]);
    }
}
