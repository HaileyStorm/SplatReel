//! Stage 3: Collision-free 2D attribute atlas packing, quantization, 2D spatial prediction,
//! Zstd/rANS plane compression, and bit-exact GPU `vec4<u32>` splat packing.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::{FRAC_1_SQRT_2, SQRT_2};

use crate::codec::{FrameDecoder, FrameEncoder};
use crate::error::{check, Error, Result};
use crate::rans;

use super::math::{round_f32, sqrt_f32};
use super::wire::{
    parse_atlas_container, AtlasHeader, AtlasPredictor, PlaneCodec, PlaneId, PlaneTableEntry,
    ATLAS_HEADER_SIZE, ATLAS_VERSION, FLAG_COMPACT_ROT_8BIT, FLAG_HAS_SH1, FLAG_RANS_PLANES,
    FLAG_ZSTD_PLANES, PLANE_ENTRY_SIZE,
};
use super::{AtlasInfo, AtlasOptions, DecodedAtlas, Gaussian3D};

/// GPU plane index constants for [`DecodedAtlasPlanes::to_gpu_plane_words`] and `atlas_unpack.wgsl`.
pub const GPU_PLANE_POS_X_HI: usize = 0;
pub const GPU_PLANE_POS_X_LO: usize = 1;
pub const GPU_PLANE_POS_Y_HI: usize = 2;
pub const GPU_PLANE_POS_Y_LO: usize = 3;
pub const GPU_PLANE_POS_Z_HI: usize = 4;
pub const GPU_PLANE_POS_Z_LO: usize = 5;
pub const GPU_PLANE_SCALE_X: usize = 6;
pub const GPU_PLANE_SCALE_Y: usize = 7;
pub const GPU_PLANE_SCALE_Z: usize = 8;
pub const GPU_PLANE_ROT_0: usize = 9;
pub const GPU_PLANE_ROT_1: usize = 10;
pub const GPU_PLANE_ROT_2: usize = 11;
pub const GPU_PLANE_OPACITY: usize = 12;
pub const GPU_PLANE_SH_DC_R: usize = 13;
pub const GPU_PLANE_SH_DC_G: usize = 14;
pub const GPU_PLANE_SH_DC_B: usize = 15;
/// Present only when `!header.compact_rot()`.
pub const GPU_PLANE_ROT_3: usize = 16;

/// Compact 16-byte (`4 x u32` / WGSL `vec4<u32>`) GPU-resident splat layout produced
/// identically by CPU [`DecodedAtlasPlanes::pack_gpu_splats`] and `atlas_unpack.wgsl`.
///
/// Word bit layout (little-endian):
/// - `words[0]`: `pos_x_u16 | (pos_y_u16 << 16)` (16-bit normalized in `[pos_min_m, pos_max_m]`)
/// - `words[1]`: `pos_z_u16 | (scale_x_u8 << 16) | (scale_y_u8 << 24)`
/// - `words[2]`: `scale_z_u8 | (rot_packed_24 << 8)`
///   where `rot_packed_24 = largest_idx_2b | (c0_7b << 2) | (c1_7b << 9) | (c2_7b << 16)`
/// - `words[3]`: `sh_dc_r_u8 | (sh_dc_g_u8 << 8) | (sh_dc_b_u8 << 16) | (opacity_u8 << 24)`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuPackedSplat {
    pub words: [u32; 4],
}

impl GpuPackedSplat {
    /// Dequantize this packed GPU splat back into a right-handed metric [`Gaussian3D`]
    /// using the bounding intervals stored in `header`.
    pub fn unpack(&self, header: &AtlasHeader) -> Gaussian3D {
        let w0 = self.words[0];
        let w1 = self.words[1];
        let w2 = self.words[2];
        let w3 = self.words[3];

        let px = (w0 & 0xffff) as u16;
        let py = ((w0 >> 16) & 0xffff) as u16;
        let pz = (w1 & 0xffff) as u16;
        let sx = ((w1 >> 16) & 0xff) as u8;
        let sy = ((w1 >> 24) & 0xff) as u8;
        let sz = (w2 & 0xff) as u8;

        let rot24 = w2 >> 8;
        let largest_idx = (rot24 & 3) as usize;
        let c0_7 = ((rot24 >> 2) & 0x7f) as u8;
        let c1_7 = ((rot24 >> 9) & 0x7f) as u8;
        let c2_7 = ((rot24 >> 16) & 0x7f) as u8;

        let dc_r = (w3 & 0xff) as u8;
        let dc_g = ((w3 >> 8) & 0xff) as u8;
        let dc_b = ((w3 >> 16) & 0xff) as u8;
        let op = ((w3 >> 24) & 0xff) as u8;

        let pos = [
            dequantize_u16(px, header.pos_min_m[0], header.pos_max_m[0], 65535),
            dequantize_u16(py, header.pos_min_m[1], header.pos_max_m[1], 65535),
            dequantize_u16(pz, header.pos_min_m[2], header.pos_max_m[2], 65535),
        ];
        let scale = [
            dequantize_u8(sx, header.scale_log_min, header.scale_log_max),
            dequantize_u8(sy, header.scale_log_min, header.scale_log_max),
            dequantize_u8(sz, header.scale_log_min, header.scale_log_max),
        ];
        let rot = unpack_quat_7bit(largest_idx, c0_7, c1_7, c2_7);
        let sh_dc = [
            dequantize_u8(dc_r, header.sh_min, header.sh_max),
            dequantize_u8(dc_g, header.sh_min, header.sh_max),
            dequantize_u8(dc_b, header.sh_min, header.sh_max),
        ];
        let opacity = dequantize_u8(op, header.opacity_min, header.opacity_max);

        Gaussian3D {
            pos,
            scale,
            rot,
            opacity,
            sh_dc,
            sh_rest: None,
        }
    }
}

/// Decoded (decompressed + 2D-unpredicted) quantized 2D attribute planes from a `WSA1` container.
///
/// Every present plane has length `header.atlas_width * header.atlas_height` bytes in row-major
/// order (`slot = row * width + col`, valid splats in `0..header.splat_count`).
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedAtlasPlanes {
    pub header: AtlasHeader,
    pub pos_x_hi: Vec<u8>,
    pub pos_x_lo: Vec<u8>,
    pub pos_y_hi: Vec<u8>,
    pub pos_y_lo: Vec<u8>,
    pub pos_z_hi: Vec<u8>,
    pub pos_z_lo: Vec<u8>,
    pub scale_x: Vec<u8>,
    pub scale_y: Vec<u8>,
    pub scale_z: Vec<u8>,
    pub rot_0: Vec<u8>,
    pub rot_1: Vec<u8>,
    pub rot_2: Vec<u8>,
    /// Present (`Some`) iff `!header.compact_rot()`.
    pub rot_3: Option<Vec<u8>>,
    pub opacity: Vec<u8>,
    pub sh_dc_r: Vec<u8>,
    pub sh_dc_g: Vec<u8>,
    pub sh_dc_b: Vec<u8>,
    /// Present (`Some`, 9 planes) iff `header.has_sh1()`.
    pub sh1: Option<[Vec<u8>; 9]>,
}

impl DecodedAtlasPlanes {
    /// Number of planes packed into the flat GPU input buffer (`16` compact rot, `17` full rot).
    #[inline]
    pub const fn gpu_plane_count(&self) -> usize {
        if self.header.compact_rot() {
            16
        } else {
            17
        }
    }

    /// Stride in `u32` words per plane in [`Self::to_gpu_plane_words`] (`ceil(splat_count / 4)`).
    #[inline]
    pub const fn gpu_plane_stride_words(&self) -> u32 {
        self.header.splat_count.div_ceil(4)
    }

    /// Pack the decoded quantized attribute planes into a single contiguous little-endian
    /// `Vec<u32>` storage buffer matching `atlas_unpack.wgsl` (`GPU_PLANE_*` ordering).
    pub fn to_gpu_plane_words(&self) -> Vec<u32> {
        let n = self.header.splat_count as usize;
        let stride = self.gpu_plane_stride_words() as usize;
        let plane_count = self.gpu_plane_count();
        let mut out = vec![0u32; plane_count * stride];

        let mut pack_one = |plane_idx: usize, src: &[u8]| {
            let dst = &mut out[plane_idx * stride..(plane_idx + 1) * stride];
            let full = n / 4;
            for (w, slot) in dst.iter_mut().enumerate().take(full) {
                let b = w * 4;
                *slot = u32::from_le_bytes([src[b], src[b + 1], src[b + 2], src[b + 3]]);
            }
            let rem = n % 4;
            if rem != 0 {
                let b = full * 4;
                let mut bytes = [0u8; 4];
                bytes[..rem].copy_from_slice(&src[b..b + rem]);
                dst[full] = u32::from_le_bytes(bytes);
            }
        };

        pack_one(GPU_PLANE_POS_X_HI, &self.pos_x_hi);
        pack_one(GPU_PLANE_POS_X_LO, &self.pos_x_lo);
        pack_one(GPU_PLANE_POS_Y_HI, &self.pos_y_hi);
        pack_one(GPU_PLANE_POS_Y_LO, &self.pos_y_lo);
        pack_one(GPU_PLANE_POS_Z_HI, &self.pos_z_hi);
        pack_one(GPU_PLANE_POS_Z_LO, &self.pos_z_lo);
        pack_one(GPU_PLANE_SCALE_X, &self.scale_x);
        pack_one(GPU_PLANE_SCALE_Y, &self.scale_y);
        pack_one(GPU_PLANE_SCALE_Z, &self.scale_z);
        pack_one(GPU_PLANE_ROT_0, &self.rot_0);
        pack_one(GPU_PLANE_ROT_1, &self.rot_1);
        pack_one(GPU_PLANE_ROT_2, &self.rot_2);
        pack_one(GPU_PLANE_OPACITY, &self.opacity);
        pack_one(GPU_PLANE_SH_DC_R, &self.sh_dc_r);
        pack_one(GPU_PLANE_SH_DC_G, &self.sh_dc_g);
        pack_one(GPU_PLANE_SH_DC_B, &self.sh_dc_b);
        if let Some(ref rot3) = self.rot_3 {
            pack_one(GPU_PLANE_ROT_3, rot3);
        }
        out
    }

    /// Pack decoded quantized planes into `splat_count` [`GpuPackedSplat`] records
    /// using the exact integer bit-packing performed by `atlas_unpack.wgsl`.
    pub fn pack_gpu_splats(&self) -> Vec<GpuPackedSplat> {
        let n = self.header.splat_count as usize;
        let pos_bits = u32::from(self.header.pos_bits);
        let qmax = (1u32 << pos_bits) - 1;
        let compact_rot = self.header.compact_rot();
        let rot3 = self.rot_3.as_deref();
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let px_raw = (u32::from(self.pos_x_hi[i]) << 8) | u32::from(self.pos_x_lo[i]);
            let py_raw = (u32::from(self.pos_y_hi[i]) << 8) | u32::from(self.pos_y_lo[i]);
            let pz_raw = (u32::from(self.pos_z_hi[i]) << 8) | u32::from(self.pos_z_lo[i]);

            let (px16, py16, pz16) = if pos_bits == 16 {
                (px_raw, py_raw, pz_raw)
            } else {
                let half = qmax >> 1;
                (
                    (px_raw * 65535 + half) / qmax,
                    (py_raw * 65535 + half) / qmax,
                    (pz_raw * 65535 + half) / qmax,
                )
            };

            let sx = u32::from(self.scale_x[i]);
            let sy = u32::from(self.scale_y[i]);
            let sz = u32::from(self.scale_z[i]);

            let r0 = u32::from(self.rot_0[i]);
            let r1 = u32::from(self.rot_1[i]);
            let r2 = u32::from(self.rot_2[i]);

            let (k, c0, c1, c2) = if compact_rot {
                let k = (r0 & 1) | ((r1 & 1) << 1);
                (k, r0 >> 1, r1 >> 1, r2 & 0x7f)
            } else {
                let r3 = u32::from(rot3.map_or(0, |p| p[i]));
                let k = r3 & 3;
                let u0 = (r0 << 2) | ((r3 >> 2) & 3);
                let u1 = (r1 << 2) | ((r3 >> 4) & 3);
                let u2 = (r2 << 2) | ((r3 >> 6) & 3);
                (
                    k,
                    (u0 * 127 + 511) / 1023,
                    (u1 * 127 + 511) / 1023,
                    (u2 * 127 + 511) / 1023,
                )
            };
            let rot24 = k | (c0 << 2) | (c1 << 9) | (c2 << 16);

            let dc_r = u32::from(self.sh_dc_r[i]);
            let dc_g = u32::from(self.sh_dc_g[i]);
            let dc_b = u32::from(self.sh_dc_b[i]);
            let op = u32::from(self.opacity[i]);

            let w0 = px16 | (py16 << 16);
            let w1 = pz16 | (sx << 16) | (sy << 24);
            let w2 = sz | (rot24 << 8);
            let w3 = dc_r | (dc_g << 8) | (dc_b << 16) | (op << 24);
            out.push(GpuPackedSplat {
                words: [w0, w1, w2, w3],
            });
        }
        out
    }

    /// Flat `4 * splat_count` `u32` words matching [`Self::pack_gpu_splats`].
    pub fn pack_gpu_splats_flat(&self) -> Vec<u32> {
        let packed = self.pack_gpu_splats();
        let mut flat = Vec::with_capacity(packed.len() * 4);
        for s in packed {
            flat.extend_from_slice(&s.words);
        }
        flat
    }

    /// Full-precision CPU dequantization of all decoded planes into [`Gaussian3D`] records
    /// (preserving 10-bit quaternion precision and optional degree-1 spherical harmonics).
    pub fn unpack_to_gaussians(&self) -> Vec<Gaussian3D> {
        let n = self.header.splat_count as usize;
        let h = &self.header;
        let qmax = (1u32 << h.pos_bits) - 1;
        let compact_rot = h.compact_rot();
        let rot3 = self.rot_3.as_deref();
        let mut out = Vec::with_capacity(n);

        for i in 0..n {
            let px = (u16::from(self.pos_x_hi[i]) << 8) | u16::from(self.pos_x_lo[i]);
            let py = (u16::from(self.pos_y_hi[i]) << 8) | u16::from(self.pos_y_lo[i]);
            let pz = (u16::from(self.pos_z_hi[i]) << 8) | u16::from(self.pos_z_lo[i]);

            let pos = [
                dequantize_u16(px, h.pos_min_m[0], h.pos_max_m[0], qmax),
                dequantize_u16(py, h.pos_min_m[1], h.pos_max_m[1], qmax),
                dequantize_u16(pz, h.pos_min_m[2], h.pos_max_m[2], qmax),
            ];
            let scale = [
                dequantize_u8(self.scale_x[i], h.scale_log_min, h.scale_log_max),
                dequantize_u8(self.scale_y[i], h.scale_log_min, h.scale_log_max),
                dequantize_u8(self.scale_z[i], h.scale_log_min, h.scale_log_max),
            ];

            let r0 = self.rot_0[i];
            let r1 = self.rot_1[i];
            let r2 = self.rot_2[i];
            let rot = if compact_rot {
                let k = usize::from((r0 & 1) | ((r1 & 1) << 1));
                unpack_quat_7bit(k, r0 >> 1, r1 >> 1, r2 & 0x7f)
            } else {
                let r3 = rot3.map_or(0, |p| p[i]);
                let k = usize::from(r3 & 3);
                let u0 = (u16::from(r0) << 2) | u16::from((r3 >> 2) & 3);
                let u1 = (u16::from(r1) << 2) | u16::from((r3 >> 4) & 3);
                let u2 = (u16::from(r2) << 2) | u16::from((r3 >> 6) & 3);
                unpack_quat_10bit(k, u0, u1, u2)
            };

            let opacity = dequantize_u8(self.opacity[i], h.opacity_min, h.opacity_max);
            let sh_dc = [
                dequantize_u8(self.sh_dc_r[i], h.sh_min, h.sh_max),
                dequantize_u8(self.sh_dc_g[i], h.sh_min, h.sh_max),
                dequantize_u8(self.sh_dc_b[i], h.sh_min, h.sh_max),
            ];
            let sh_rest = self.sh1.as_ref().map(|planes| {
                let mut rest = [[0.0f32; 3]; 3];
                for c in 0..3 {
                    for ch in 0..3 {
                        rest[c][ch] =
                            dequantize_u8(planes[c * 3 + ch][i], h.sh_min, h.sh_max);
                    }
                }
                rest
            });

            out.push(Gaussian3D {
                pos,
                scale,
                rot,
                opacity,
                sh_dc,
                sh_rest,
            });
        }
        out
    }
}

#[inline]
fn quantize_u16(val: f32, lo: f32, hi: f32, qmax: u32) -> u16 {
    if !val.is_finite() || hi <= lo || qmax == 0 {
        return 0;
    }
    let t = ((val - lo) / (hi - lo)).clamp(0.0, 1.0);
    (round_f32(t * (qmax as f32)) as u32).min(qmax) as u16
}

#[inline]
fn dequantize_u16(q: u16, lo: f32, hi: f32, qmax: u32) -> f32 {
    if hi <= lo || qmax == 0 {
        return lo;
    }
    lo + (f32::from(q) / (qmax as f32)) * (hi - lo)
}

#[inline]
fn quantize_u8(val: f32, lo: f32, hi: f32) -> u8 {
    if !val.is_finite() || hi <= lo {
        return 0;
    }
    let t = ((val - lo) / (hi - lo)).clamp(0.0, 1.0);
    (round_f32(t * 255.0) as u32).min(255) as u8
}

#[inline]
fn dequantize_u8(q: u8, lo: f32, hi: f32) -> f32 {
    if hi <= lo {
        return lo;
    }
    lo + (f32::from(q) / 255.0) * (hi - lo)
}

/// Normalize a quaternion `(w, x, y, z)` and canonicalize `w >= 0.0`.
#[inline]
pub(crate) fn canonicalize_quat(q: [f32; 4]) -> [f32; 4] {
    let mut c = [
        if q[0].is_finite() { q[0] } else { 0.0 },
        if q[1].is_finite() { q[1] } else { 0.0 },
        if q[2].is_finite() { q[2] } else { 0.0 },
        if q[3].is_finite() { q[3] } else { 0.0 },
    ];
    let norm = sqrt_f32(c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3]);
    if norm < 1e-12 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let inv = 1.0 / norm;
    for v in &mut c {
        *v *= inv;
    }
    if c[0] < 0.0 {
        for v in &mut c {
            *v = -*v;
        }
    }
    c
}

#[inline]
fn smallest_three_components(q: [f32; 4]) -> (usize, [f32; 3]) {
    let mut qn = canonicalize_quat(q);
    let mut k = 0usize;
    let mut best = qn[0].abs();
    for (i, &v) in qn.iter().enumerate().skip(1) {
        let a = v.abs();
        if a > best {
            best = a;
            k = i;
        }
    }
    if qn[k] < 0.0 {
        for v in &mut qn {
            *v = -*v;
        }
    }
    let mut comps = [0.0f32; 3];
    let mut dst = 0usize;
    for (i, &v) in qn.iter().enumerate() {
        if i != k {
            comps[dst] = v;
            dst += 1;
        }
    }
    (k, comps)
}

#[inline]
fn pack_quat_10bit(q: [f32; 4]) -> (u8, u8, u8, u8) {
    let (k, c) = smallest_three_components(q);
    let mut u = [0u16; 3];
    for i in 0..3 {
        let t = ((c[i] * SQRT_2 + 1.0) * 0.5).clamp(0.0, 1.0);
        u[i] = (round_f32(t * 1023.0) as u32).min(1023) as u16;
    }
    let r0 = (u[0] >> 2) as u8;
    let r1 = (u[1] >> 2) as u8;
    let r2 = (u[2] >> 2) as u8;
    let r3 = (k as u8)
        | (((u[0] & 3) as u8) << 2)
        | (((u[1] & 3) as u8) << 4)
        | (((u[2] & 3) as u8) << 6);
    (r0, r1, r2, r3)
}

#[inline]
fn unpack_quat_10bit(k: usize, u0: u16, u1: u16, u2: u16) -> [f32; 4] {
    let c = [
        ((f32::from(u0) / 1023.0) * 2.0 - 1.0) * FRAC_1_SQRT_2,
        ((f32::from(u1) / 1023.0) * 2.0 - 1.0) * FRAC_1_SQRT_2,
        ((f32::from(u2) / 1023.0) * 2.0 - 1.0) * FRAC_1_SQRT_2,
    ];
    reassemble_quat(k, c)
}

#[inline]
fn pack_quat_7bit(q: [f32; 4]) -> (u8, u8, u8) {
    let (k, c) = smallest_three_components(q);
    let mut u = [0u8; 3];
    for i in 0..3 {
        let t = ((c[i] * SQRT_2 + 1.0) * 0.5).clamp(0.0, 1.0);
        u[i] = (round_f32(t * 127.0) as u32).min(127) as u8;
    }
    let r0 = (u[0] << 1) | ((k as u8) & 1);
    let r1 = (u[1] << 1) | (((k as u8) >> 1) & 1);
    let r2 = u[2];
    (r0, r1, r2)
}

#[inline]
fn unpack_quat_7bit(k: usize, u0: u8, u1: u8, u2: u8) -> [f32; 4] {
    let c = [
        ((f32::from(u0) / 127.0) * 2.0 - 1.0) * FRAC_1_SQRT_2,
        ((f32::from(u1) / 127.0) * 2.0 - 1.0) * FRAC_1_SQRT_2,
        ((f32::from(u2) / 127.0) * 2.0 - 1.0) * FRAC_1_SQRT_2,
    ];
    reassemble_quat(k, c)
}

#[inline]
fn reassemble_quat(k: usize, c: [f32; 3]) -> [f32; 4] {
    let largest = sqrt_f32((1.0 - (c[0] * c[0] + c[1] * c[1] + c[2] * c[2])).max(0.0));
    let mut q = [0.0f32; 4];
    let mut src = 0usize;
    for (i, slot) in q.iter_mut().enumerate() {
        if i == k {
            *slot = largest;
        } else {
            *slot = c[src];
            src += 1;
        }
    }
    canonicalize_quat(q)
}

// --- 2D spatial predictors (8-bit and 16-bit) ---

#[inline]
fn med_pred(a: i32, b: i32, c: i32) -> i32 {
    let lo = a.min(b);
    let hi = a.max(b);
    if c >= hi {
        lo
    } else if c <= lo {
        hi
    } else {
        a + b - c
    }
}

#[inline]
fn paeth_pred(a: i32, b: i32, c: i32) -> i32 {
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn predict_plane_u8(src: &[u8], w: usize, h: usize, pred: AtlasPredictor) -> Vec<u8> {
    if pred == AtlasPredictor::Raw {
        return src.to_vec();
    }
    let mut out = vec![0u8; w * h];
    for r in 0..h {
        let row = r * w;
        for c in 0..w {
            let i = row + c;
            let p = match (r, c, pred) {
                (0, 0, _) => 0i32,
                (0, _, _) => i32::from(src[i - 1]),
                (_, 0, _) => i32::from(src[i - w]),
                (_, _, AtlasPredictor::LeftDelta) => i32::from(src[i - 1]),
                (_, _, AtlasPredictor::Med2d) => {
                    med_pred(i32::from(src[i - 1]), i32::from(src[i - w]), i32::from(src[i - w - 1]))
                }
                (_, _, AtlasPredictor::Paeth2d) => {
                    paeth_pred(i32::from(src[i - 1]), i32::from(src[i - w]), i32::from(src[i - w - 1]))
                }
                (_, _, AtlasPredictor::Raw) => 0,
            };
            out[i] = src[i].wrapping_sub(p as u8);
        }
    }
    out
}

fn unpredict_plane_u8(res: &[u8], w: usize, h: usize, pred: AtlasPredictor) -> Vec<u8> {
    if pred == AtlasPredictor::Raw {
        return res.to_vec();
    }
    let mut out = vec![0u8; w * h];
    for r in 0..h {
        let row = r * w;
        for c in 0..w {
            let i = row + c;
            let p = match (r, c, pred) {
                (0, 0, _) => 0i32,
                (0, _, _) => i32::from(out[i - 1]),
                (_, 0, _) => i32::from(out[i - w]),
                (_, _, AtlasPredictor::LeftDelta) => i32::from(out[i - 1]),
                (_, _, AtlasPredictor::Med2d) => {
                    med_pred(i32::from(out[i - 1]), i32::from(out[i - w]), i32::from(out[i - w - 1]))
                }
                (_, _, AtlasPredictor::Paeth2d) => {
                    paeth_pred(i32::from(out[i - 1]), i32::from(out[i - w]), i32::from(out[i - w - 1]))
                }
                (_, _, AtlasPredictor::Raw) => 0,
            };
            out[i] = res[i].wrapping_add(p as u8);
        }
    }
    out
}

#[inline]
fn zigzag_encode_i16(d: i16) -> u16 {
    ((d << 1) ^ (d >> 15)) as u16
}

#[inline]
fn zigzag_decode_u16(z: u16) -> u16 {
    (z >> 1) ^ 0u16.wrapping_sub(z & 1)
}

fn predict_plane_u16_split(
    vals: &[u16],
    w: usize,
    h: usize,
    pred: AtlasPredictor,
) -> (Vec<u8>, Vec<u8>) {
    let n = w * h;
    let mut hi = vec![0u8; n];
    let mut lo = vec![0u8; n];
    if pred == AtlasPredictor::Raw {
        for i in 0..n {
            hi[i] = (vals[i] >> 8) as u8;
            lo[i] = vals[i] as u8;
        }
        return (hi, lo);
    }
    for r in 0..h {
        let row = r * w;
        for c in 0..w {
            let i = row + c;
            let p = match (r, c, pred) {
                (0, 0, _) => 0i32,
                (0, _, _) => i32::from(vals[i - 1]),
                (_, 0, _) => i32::from(vals[i - w]),
                (_, _, AtlasPredictor::LeftDelta) => i32::from(vals[i - 1]),
                (_, _, AtlasPredictor::Med2d) => med_pred(
                    i32::from(vals[i - 1]),
                    i32::from(vals[i - w]),
                    i32::from(vals[i - w - 1]),
                ),
                (_, _, AtlasPredictor::Paeth2d) => paeth_pred(
                    i32::from(vals[i - 1]),
                    i32::from(vals[i - w]),
                    i32::from(vals[i - w - 1]),
                ),
                (_, _, AtlasPredictor::Raw) => 0,
            }
            .clamp(0, 65535) as u16;
            let d = vals[i].wrapping_sub(p) as i16;
            let z = zigzag_encode_i16(d);
            hi[i] = (z >> 8) as u8;
            lo[i] = z as u8;
        }
    }
    (hi, lo)
}

fn unpredict_plane_u16_split(
    hi_in: &[u8],
    lo_in: &[u8],
    w: usize,
    h: usize,
    pred: AtlasPredictor,
    qmax: u16,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let n = w * h;
    if pred == AtlasPredictor::Raw {
        if qmax < 65535 {
            for i in 0..n {
                let v = (u16::from(hi_in[i]) << 8) | u16::from(lo_in[i]);
                check(v <= qmax, "WSA1 quantized position exceeds pos_bits")?;
            }
        }
        return Ok((hi_in.to_vec(), lo_in.to_vec()));
    }
    let mut vals = vec![0u16; n];
    let mut hi_out = vec![0u8; n];
    let mut lo_out = vec![0u8; n];
    for r in 0..h {
        let row = r * w;
        for c in 0..w {
            let i = row + c;
            let p = match (r, c, pred) {
                (0, 0, _) => 0i32,
                (0, _, _) => i32::from(vals[i - 1]),
                (_, 0, _) => i32::from(vals[i - w]),
                (_, _, AtlasPredictor::LeftDelta) => i32::from(vals[i - 1]),
                (_, _, AtlasPredictor::Med2d) => med_pred(
                    i32::from(vals[i - 1]),
                    i32::from(vals[i - w]),
                    i32::from(vals[i - w - 1]),
                ),
                (_, _, AtlasPredictor::Paeth2d) => paeth_pred(
                    i32::from(vals[i - 1]),
                    i32::from(vals[i - w]),
                    i32::from(vals[i - w - 1]),
                ),
                (_, _, AtlasPredictor::Raw) => 0,
            }
            .clamp(0, 65535) as u16;
            let z = (u16::from(hi_in[i]) << 8) | u16::from(lo_in[i]);
            let v = p.wrapping_add(zigzag_decode_u16(z));
            check(v <= qmax, "WSA1 quantized position exceeds pos_bits")?;
            vals[i] = v;
            hi_out[i] = (v >> 8) as u8;
            lo_out[i] = v as u8;
        }
    }
    Ok((hi_out, lo_out))
}

// --- Pure safe #![no_std] 4-state 12-bit rANS single-plane codec ---

const RANS_BITS: u32 = 12;
const RANS_TOTAL: u32 = 1 << RANS_BITS;
const RANS_LOWER: u32 = 65536;

static RANS_RECIP_U64: [u64; 4097] = {
    let mut lut = [0u64; 4097];
    let mut w = 1usize;
    while w <= 4096 {
        lut[w] = (1u64 << 44).div_ceil(w as u64);
        w += 1;
    }
    lut
};

#[inline(always)]
fn rans_div_safe(x: u32, width: u32) -> u32 {
    ((u64::from(x) * RANS_RECIP_U64[width as usize]) >> 44) as u32
}

/// Encode a single byte plane using zero-`unsafe` 4-state 12-bit rANS with sparse table header.
pub(crate) fn rans_encode_plane(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    if n == 0 {
        return vec![0, 0];
    }

    let mut freq = [0u32; 256];
    for &b in src {
        freq[b as usize] += 1;
    }

    let mut active_count = 0usize;
    let mut first_sym = 0u8;
    for (sym, &c) in freq.iter().enumerate() {
        if c != 0 {
            if active_count == 0 {
                first_sym = sym as u8;
            }
            active_count += 1;
        }
    }
    if active_count <= 1 {
        return vec![0u8, first_sym];
    }

    // Optimal 12-bit frequency normalization (safe helper reused from crate::rans::context).
    rans::context::refine(&mut freq);

    let mut base = [0u32; 256];
    let mut sum = 0u32;
    let mut active_syms = Vec::with_capacity(active_count);
    for (sym, &w) in freq.iter().enumerate() {
        if w != 0 {
            base[sym] = sum;
            sum += w;
            active_syms.push((sym as u8, w as u16));
        }
    }

    let mut out = Vec::with_capacity(2 + active_syms.len() * 3 + n + 16);
    out.push(1u8); // mode 1 = 4-state 12-bit rANS
    out.push((active_syms.len() - 1) as u8);
    for (sym, w) in active_syms {
        out.push(sym);
        out.extend_from_slice(&w.to_le_bytes());
    }

    let mut state = [RANS_LOWER; 4];
    for i in (0..n).rev() {
        let sym = src[i] as usize;
        let width = freq[sym];
        let x = &mut state[i & 3];
        if (*x >> (32 - RANS_BITS)) >= width {
            out.push(*x as u8);
            out.push((*x >> 8) as u8);
            *x >>= 16;
        }
        let q = rans_div_safe(*x, width);
        *x = *x + q * (RANS_TOTAL - width) + base[sym];
    }
    for s in state {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// Decode a single byte plane encoded by [`rans_encode_plane`], strictly rejecting corrupt streams.
pub(crate) fn rans_decode_plane(data: &[u8], dst: &mut [u8]) -> Result<()> {
    check(!data.is_empty(), "Empty rANS plane")?;
    let mode = data[0];
    if mode == 0 {
        check(data.len() == 2, "Invalid constant rANS plane")?;
        dst.fill(data[1]);
        return Ok(());
    }
    check(mode == 1, "Unknown rANS plane mode")?;
    check(data.len() >= 2 + 16, "Truncated rANS plane header")?;

    let m = usize::from(data[1]) + 1;
    let header_end = 2 + m * 3;
    check(
        data.len() >= header_end + 16,
        "Truncated rANS frequency table",
    )?;
    let stream_bytes = data.len() - header_end - 16;
    check(stream_bytes.is_multiple_of(2), "Odd rANS renorm byte count")?;

    let mut lut = [0u32; RANS_TOTAL as usize];
    let mut sum = 0u32;
    let mut prev_sym: Option<u8> = None;
    for k in 0..m {
        let off = 2 + k * 3;
        let sym = data[off];
        if let Some(prev) = prev_sym {
            check(sym > prev, "Unsorted rANS symbol table")?;
        }
        prev_sym = Some(sym);
        let width = u32::from(u16::from_le_bytes([data[off + 1], data[off + 2]]));
        check(width > 0 && sum + width <= RANS_TOTAL, "Invalid rANS frequency")?;
        let entry = ((width - 1) << 20) | (sum << 8) | u32::from(sym);
        lut[sum as usize..(sum + width) as usize].fill(entry);
        sum += width;
    }
    check(sum == RANS_TOTAL, "Incomplete rANS frequency table")?;

    let mut pos = data.len() - 16;
    let mut state = [0u32; 4];
    for (j, s) in state.iter_mut().enumerate() {
        let o = pos + j * 4;
        *s = u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
        check(*s >= RANS_LOWER, "Invalid initial rANS state")?;
    }

    let n = dst.len();
    let [mut s0, mut s1, mut s2, mut s3] = state;
    let mut i = 0usize;

    #[inline(always)]
    fn step_and_refill(
        s: &mut u32,
        lut: &[u32; 4096],
        data: &[u8],
        pos: &mut usize,
        header_end: usize,
    ) -> Result<u8> {
        let r = *s & (RANS_TOTAL - 1);
        let e = lut[r as usize];
        let sym = e as u8;
        *s = ((e >> 20) + 1) * (*s >> RANS_BITS) + r - ((e >> 8) & (RANS_TOTAL - 1));
        if *s < RANS_LOWER {
            check(*pos >= header_end + 2, "Truncated rANS bitstream")?;
            *pos -= 2;
            let w = u32::from(u16::from_le_bytes([data[*pos], data[*pos + 1]]));
            *s = (*s << 16) | w;
        }
        Ok(sym)
    }

    while i + 4 <= n {
        dst[i] = step_and_refill(&mut s0, &lut, data, &mut pos, header_end)?;
        dst[i + 1] = step_and_refill(&mut s1, &lut, data, &mut pos, header_end)?;
        dst[i + 2] = step_and_refill(&mut s2, &lut, data, &mut pos, header_end)?;
        dst[i + 3] = step_and_refill(&mut s3, &lut, data, &mut pos, header_end)?;
        i += 4;
    }

    state = [s0, s1, s2, s3];
    while i < n {
        dst[i] = step_and_refill(&mut state[i & 3], &lut, data, &mut pos, header_end)?;
        i += 1;
    }

    for s in state {
        check(s == RANS_LOWER, "Invalid final rANS state")?;
    }
    check(pos == header_end, "Trailing rANS bitstream bytes")?;
    Ok(())
}

// --- Stage 3 container encoder & decoder ---

struct QuantizedBounds {
    pos_min: [f32; 3],
    pos_max: [f32; 3],
    scale_min: f32,
    scale_max: f32,
    sh_min: f32,
    sh_max: f32,
    op_min: f32,
    op_max: f32,
}

fn compute_attribute_bounds(splats: &[Gaussian3D], include_sh1: bool) -> QuantizedBounds {
    let mut pos_min = [f32::INFINITY; 3];
    let mut pos_max = [f32::NEG_INFINITY; 3];
    let mut scale_min = f32::INFINITY;
    let mut scale_max = f32::NEG_INFINITY;
    let mut sh_min = f32::INFINITY;
    let mut sh_max = f32::NEG_INFINITY;
    let mut op_min = f32::INFINITY;
    let mut op_max = f32::NEG_INFINITY;

    for s in splats {
        for a in 0..3 {
            let p = if s.pos[a].is_finite() { s.pos[a] } else { 0.0 };
            if p < pos_min[a] {
                pos_min[a] = p;
            }
            if p > pos_max[a] {
                pos_max[a] = p;
            }
            let sc = if s.scale[a].is_finite() {
                s.scale[a]
            } else {
                0.0
            };
            if sc < scale_min {
                scale_min = sc;
            }
            if sc > scale_max {
                scale_max = sc;
            }
            let dc = if s.sh_dc[a].is_finite() {
                s.sh_dc[a]
            } else {
                0.0
            };
            if dc < sh_min {
                sh_min = dc;
            }
            if dc > sh_max {
                sh_max = dc;
            }
        }
        if include_sh1 {
            if let Some(rest) = s.sh_rest {
                for coeff in rest {
                    for ch in coeff {
                        let v = if ch.is_finite() { ch } else { 0.0 };
                        if v < sh_min {
                            sh_min = v;
                        }
                        if v > sh_max {
                            sh_max = v;
                        }
                    }
                }
            } else {
                if 0.0 < sh_min {
                    sh_min = 0.0;
                }
                if 0.0 > sh_max {
                    sh_max = 0.0;
                }
            }
        }
        let op = if s.opacity.is_finite() {
            s.opacity
        } else {
            0.0
        };
        if op < op_min {
            op_min = op;
        }
        if op > op_max {
            op_max = op;
        }
    }

    QuantizedBounds {
        pos_min,
        pos_max,
        scale_min,
        scale_max,
        sh_min,
        sh_max,
        op_min,
        op_max,
    }
}

/// Pack ordered Gaussians into a `WSA1` byte stream using Stage 3 quantization, 2D prediction,
/// and the configured plane codec (`Zstd`, `Rans`, or `Raw`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_ordered_atlas<E: FrameEncoder>(
    ordered: &[Gaussian3D],
    width: u32,
    height: u32,
    opts: &AtlasOptions,
    input_splat_count: u32,
    occupied_cells: u32,
    boundary_cells_total: u32,
    boundary_cells_retained: u32,
    mut zstd_encoder: Option<&mut E>,
) -> Result<(Vec<u8>, AtlasInfo)> {
    let n = ordered.len();
    check(n > 0, "Cannot pack empty atlas")?;
    check(
        (12..=16).contains(&opts.pos_bits),
        "Invalid pos_bits (expected 12..=16)",
    )?;
    if opts.plane_codec == PlaneCodec::Zstd {
        check(
            (1..=19).contains(&opts.zstd_level),
            "Invalid zstd_level (expected 1..=19)",
        )?;
        check(
            zstd_encoder.is_some(),
            "Zstd plane codec requires a FrameEncoder",
        )?;
    }

    let w = width as usize;
    let h = height as usize;
    let pixels = w
        .checked_mul(h)
        .ok_or(Error::Invalid("Atlas pixel count overflow"))?;
    check(pixels >= n, "Atlas dimensions smaller than splat count")?;

    let bounds = compute_attribute_bounds(ordered, opts.include_sh1);
    let qmax = (1u32 << opts.pos_bits) - 1;

    // Materialize 2D planes with trailing neighbor replication for padded cells [n..pixels].
    let mut px = vec![0u16; pixels];
    let mut py = vec![0u16; pixels];
    let mut pz = vec![0u16; pixels];
    let mut sx = vec![0u8; pixels];
    let mut sy = vec![0u8; pixels];
    let mut sz = vec![0u8; pixels];
    let mut r0 = vec![0u8; pixels];
    let mut r1 = vec![0u8; pixels];
    let mut r2 = vec![0u8; pixels];
    let mut r3 = if opts.compact_rot {
        Vec::new()
    } else {
        vec![0u8; pixels]
    };
    let mut op = vec![0u8; pixels];
    let mut dc_r = vec![0u8; pixels];
    let mut dc_g = vec![0u8; pixels];
    let mut dc_b = vec![0u8; pixels];
    let mut sh1_planes: Option<[Vec<u8>; 9]> = if opts.include_sh1 {
        Some(core::array::from_fn(|_| vec![0u8; pixels]))
    } else {
        None
    };

    for i in 0..pixels {
        let s = &ordered[i.min(n - 1)];
        px[i] = quantize_u16(s.pos[0], bounds.pos_min[0], bounds.pos_max[0], qmax);
        py[i] = quantize_u16(s.pos[1], bounds.pos_min[1], bounds.pos_max[1], qmax);
        pz[i] = quantize_u16(s.pos[2], bounds.pos_min[2], bounds.pos_max[2], qmax);

        sx[i] = quantize_u8(s.scale[0], bounds.scale_min, bounds.scale_max);
        sy[i] = quantize_u8(s.scale[1], bounds.scale_min, bounds.scale_max);
        sz[i] = quantize_u8(s.scale[2], bounds.scale_min, bounds.scale_max);

        if opts.compact_rot {
            let (b0, b1, b2) = pack_quat_7bit(s.rot);
            r0[i] = b0;
            r1[i] = b1;
            r2[i] = b2;
        } else {
            let (b0, b1, b2, b3) = pack_quat_10bit(s.rot);
            r0[i] = b0;
            r1[i] = b1;
            r2[i] = b2;
            r3[i] = b3;
        }

        op[i] = quantize_u8(s.opacity, bounds.op_min, bounds.op_max);
        dc_r[i] = quantize_u8(s.sh_dc[0], bounds.sh_min, bounds.sh_max);
        dc_g[i] = quantize_u8(s.sh_dc[1], bounds.sh_min, bounds.sh_max);
        dc_b[i] = quantize_u8(s.sh_dc[2], bounds.sh_min, bounds.sh_max);

        if let Some(ref mut sh1) = sh1_planes {
            let rest = s.sh_rest.unwrap_or([[0.0; 3]; 3]);
            for c in 0..3 {
                for ch in 0..3 {
                    sh1[c * 3 + ch][i] = quantize_u8(rest[c][ch], bounds.sh_min, bounds.sh_max);
                }
            }
        }
    }

    let smooth_pred = opts.predictor.unwrap_or(AtlasPredictor::Med2d);
    let rot3_pred = opts.predictor.unwrap_or(AtlasPredictor::Raw);

    // Apply 2D prediction to every plane.
    let (px_hi, px_lo) = predict_plane_u16_split(&px, w, h, smooth_pred);
    let (py_hi, py_lo) = predict_plane_u16_split(&py, w, h, smooth_pred);
    let (pz_hi, pz_lo) = predict_plane_u16_split(&pz, w, h, smooth_pred);

    let mut raw_planes: Vec<(PlaneId, AtlasPredictor, Vec<u8>)> = Vec::with_capacity(26);
    raw_planes.push((PlaneId::PosXHi, smooth_pred, px_hi));
    raw_planes.push((PlaneId::PosXLo, smooth_pred, px_lo));
    raw_planes.push((PlaneId::PosYHi, smooth_pred, py_hi));
    raw_planes.push((PlaneId::PosYLo, smooth_pred, py_lo));
    raw_planes.push((PlaneId::PosZHi, smooth_pred, pz_hi));
    raw_planes.push((PlaneId::PosZLo, smooth_pred, pz_lo));
    raw_planes.push((PlaneId::ScaleX, smooth_pred, predict_plane_u8(&sx, w, h, smooth_pred)));
    raw_planes.push((PlaneId::ScaleY, smooth_pred, predict_plane_u8(&sy, w, h, smooth_pred)));
    raw_planes.push((PlaneId::ScaleZ, smooth_pred, predict_plane_u8(&sz, w, h, smooth_pred)));
    raw_planes.push((PlaneId::Rot0, smooth_pred, predict_plane_u8(&r0, w, h, smooth_pred)));
    raw_planes.push((PlaneId::Rot1, smooth_pred, predict_plane_u8(&r1, w, h, smooth_pred)));
    raw_planes.push((PlaneId::Rot2, smooth_pred, predict_plane_u8(&r2, w, h, smooth_pred)));
    if !opts.compact_rot {
        raw_planes.push((PlaneId::Rot3, rot3_pred, predict_plane_u8(&r3, w, h, rot3_pred)));
    }
    raw_planes.push((PlaneId::Opacity, smooth_pred, predict_plane_u8(&op, w, h, smooth_pred)));
    raw_planes.push((PlaneId::ShDcR, smooth_pred, predict_plane_u8(&dc_r, w, h, smooth_pred)));
    raw_planes.push((PlaneId::ShDcG, smooth_pred, predict_plane_u8(&dc_g, w, h, smooth_pred)));
    raw_planes.push((PlaneId::ShDcB, smooth_pred, predict_plane_u8(&dc_b, w, h, smooth_pred)));
    if let Some(sh1) = sh1_planes {
        let sh1_ids = [
            PlaneId::Sh1_0,
            PlaneId::Sh1_1,
            PlaneId::Sh1_2,
            PlaneId::Sh1_3,
            PlaneId::Sh1_4,
            PlaneId::Sh1_5,
            PlaneId::Sh1_6,
            PlaneId::Sh1_7,
            PlaneId::Sh1_8,
        ];
        for (pid, plane) in sh1_ids.into_iter().zip(sh1) {
            raw_planes.push((pid, smooth_pred, predict_plane_u8(&plane, w, h, smooth_pred)));
        }
    }

    // Compress each plane with the selected entropy codec.
    let mut table = Vec::with_capacity(raw_planes.len());
    let mut compressed_payloads: Vec<Vec<u8>> = Vec::with_capacity(raw_planes.len());
    let mut total_uncompressed = 0usize;
    let mut total_compressed = 0usize;

    for (plane_id, predictor, raw) in raw_planes {
        let raw_len = raw.len();
        total_uncompressed += raw_len;
        let payload = match opts.plane_codec {
            PlaneCodec::Raw => raw,
            PlaneCodec::Zstd => {
                let enc = zstd_encoder
                    .as_deref_mut()
                    .ok_or(Error::Invalid("Zstd plane codec requires a FrameEncoder"))?;
                enc.compress(&raw, opts.zstd_level)?
            }
            PlaneCodec::Rans => rans_encode_plane(&raw),
        };
        total_compressed += payload.len();
        table.push(PlaneTableEntry {
            plane_id,
            predictor,
            uncompressed_len: u32::try_from(raw_len)
                .map_err(|_| Error::Invalid("WSA1 plane length overflow"))?,
            compressed_len: u32::try_from(payload.len())
                .map_err(|_| Error::Invalid("WSA1 compressed plane overflow"))?,
        });
        compressed_payloads.push(payload);
    }

    let mut flags = 0u8;
    if opts.include_sh1 {
        flags |= FLAG_HAS_SH1;
    }
    if opts.compact_rot {
        flags |= FLAG_COMPACT_ROT_8BIT;
    }
    match opts.plane_codec {
        PlaneCodec::Raw => {}
        PlaneCodec::Zstd => flags |= FLAG_ZSTD_PLANES,
        PlaneCodec::Rans => flags |= FLAG_RANS_PLANES,
    }

    let mut header = AtlasHeader {
        version: ATLAS_VERSION,
        flags,
        pos_bits: opts.pos_bits,
        splat_count: n as u32,
        atlas_width: width,
        atlas_height: height,
        pos_min_m: bounds.pos_min,
        pos_max_m: bounds.pos_max,
        scale_log_min: bounds.scale_min,
        scale_log_max: bounds.scale_max,
        sh_min: bounds.sh_min,
        sh_max: bounds.sh_max,
        opacity_min: bounds.op_min,
        opacity_max: bounds.op_max,
        header_crc32: 0,
    };
    header.validate()?;
    let header_bytes = header.to_le_bytes();

    let total_size = ATLAS_HEADER_SIZE + table.len() * PLANE_ENTRY_SIZE + total_compressed;
    let mut out = Vec::with_capacity(total_size);
    out.extend_from_slice(&header_bytes);
    for entry in &table {
        entry.write_le(&mut out);
    }
    for payload in compressed_payloads {
        out.extend_from_slice(&payload);
    }

    let info = AtlasInfo {
        header,
        input_splat_count,
        kept_splat_count: n as u32,
        occupied_cells,
        boundary_cells_total,
        boundary_cells_retained,
        total_uncompressed_plane_bytes: total_uncompressed,
        total_compressed_plane_bytes: total_compressed,
        encoded_bytes: out.len(),
        planes: table,
    };
    Ok((out, info))
}

/// Decode a `WSA1` byte stream into decompressed, 2D-unpredicted quantized attribute planes.
pub fn decode_atlas_planes_with<D: FrameDecoder>(
    data: &[u8],
    decoder: &mut D,
) -> Result<DecodedAtlasPlanes> {
    let parsed = parse_atlas_container(data)?;
    let header = parsed.header;
    let w = header.atlas_width as usize;
    let h = header.atlas_height as usize;
    let pixels = header.atlas_pixels();
    let codec = header.plane_codec();

    let mut raw_slots: [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT] =
        core::array::from_fn(|_| None);

    for (entry, payload) in parsed.entries {
        let mut buf = vec![0u8; pixels];
        match codec {
            PlaneCodec::Raw => buf.copy_from_slice(payload),
            PlaneCodec::Zstd => decoder.decompress_exact(payload, &mut buf)?,
            PlaneCodec::Rans => rans_decode_plane(payload, &mut buf)?,
        }
        raw_slots[entry.plane_id as usize] = Some((entry.predictor, buf));
    }

    let take = |slots: &mut [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT],
                id: PlaneId|
     -> Result<(AtlasPredictor, Vec<u8>)> {
        slots[id as usize]
            .take()
            .ok_or(Error::Invalid("Missing required WSA1 plane"))
    };

    let qmax = ((1u32 << header.pos_bits) - 1) as u16;
    let (px_pred, px_hi_raw) = take(&mut raw_slots, PlaneId::PosXHi)?;
    let (_, px_lo_raw) = take(&mut raw_slots, PlaneId::PosXLo)?;
    let (pos_x_hi, pos_x_lo) =
        unpredict_plane_u16_split(&px_hi_raw, &px_lo_raw, w, h, px_pred, qmax)?;

    let (py_pred, py_hi_raw) = take(&mut raw_slots, PlaneId::PosYHi)?;
    let (_, py_lo_raw) = take(&mut raw_slots, PlaneId::PosYLo)?;
    let (pos_y_hi, pos_y_lo) =
        unpredict_plane_u16_split(&py_hi_raw, &py_lo_raw, w, h, py_pred, qmax)?;

    let (pz_pred, pz_hi_raw) = take(&mut raw_slots, PlaneId::PosZHi)?;
    let (_, pz_lo_raw) = take(&mut raw_slots, PlaneId::PosZLo)?;
    let (pos_z_hi, pos_z_lo) =
        unpredict_plane_u16_split(&pz_hi_raw, &pz_lo_raw, w, h, pz_pred, qmax)?;

    let take_u8 = |slots: &mut [Option<(AtlasPredictor, Vec<u8>)>; PlaneId::COUNT],
                   id: PlaneId|
     -> Result<Vec<u8>> {
        let (pred, buf) = take(slots, id)?;
        Ok(unpredict_plane_u8(&buf, w, h, pred))
    };

    let scale_x = take_u8(&mut raw_slots, PlaneId::ScaleX)?;
    let scale_y = take_u8(&mut raw_slots, PlaneId::ScaleY)?;
    let scale_z = take_u8(&mut raw_slots, PlaneId::ScaleZ)?;
    let rot_0 = take_u8(&mut raw_slots, PlaneId::Rot0)?;
    let rot_1 = take_u8(&mut raw_slots, PlaneId::Rot1)?;
    let rot_2 = take_u8(&mut raw_slots, PlaneId::Rot2)?;
    let rot_3 = if header.compact_rot() {
        None
    } else {
        Some(take_u8(&mut raw_slots, PlaneId::Rot3)?)
    };
    let opacity = take_u8(&mut raw_slots, PlaneId::Opacity)?;
    let sh_dc_r = take_u8(&mut raw_slots, PlaneId::ShDcR)?;
    let sh_dc_g = take_u8(&mut raw_slots, PlaneId::ShDcG)?;
    let sh_dc_b = take_u8(&mut raw_slots, PlaneId::ShDcB)?;

    let sh1 = if header.has_sh1() {
        let sh1_ids = [
            PlaneId::Sh1_0,
            PlaneId::Sh1_1,
            PlaneId::Sh1_2,
            PlaneId::Sh1_3,
            PlaneId::Sh1_4,
            PlaneId::Sh1_5,
            PlaneId::Sh1_6,
            PlaneId::Sh1_7,
            PlaneId::Sh1_8,
        ];
        let mut planes: [Vec<u8>; 9] = core::array::from_fn(|_| Vec::new());
        for (dst, pid) in planes.iter_mut().zip(sh1_ids) {
            *dst = take_u8(&mut raw_slots, pid)?;
        }
        Some(planes)
    } else {
        None
    };

    Ok(DecodedAtlasPlanes {
        header,
        pos_x_hi,
        pos_x_lo,
        pos_y_hi,
        pos_y_lo,
        pos_z_hi,
        pos_z_lo,
        scale_x,
        scale_y,
        scale_z,
        rot_0,
        rot_1,
        rot_2,
        rot_3,
        opacity,
        sh_dc_r,
        sh_dc_g,
        sh_dc_b,
        sh1,
    })
}

/// Decode a `WSA1` container into [`DecodedAtlas`] using a caller-supplied [`FrameDecoder`].
pub fn decode_atlas_with<D: FrameDecoder>(data: &[u8], decoder: &mut D) -> Result<DecodedAtlas> {
    let planes = decode_atlas_planes_with(data, decoder)?;
    let splats = planes.unpack_to_gaussians();
    Ok(DecodedAtlas {
        header: planes.header,
        splats,
    })
}
