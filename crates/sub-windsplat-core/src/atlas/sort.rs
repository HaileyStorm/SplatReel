//! Stage 2: Deterministic spherical sort-based conditional 2D rank ordering.
//!
//! Maps centered 3D Gaussian positions to spherical coordinates `(phi, theta, r)`,
//! partitions surviving splats into `H` latitudinal bands by polar angle `theta`, and
//! sorts each band by azimuth `phi` (meridian-aligned across rows so both horizontal
//! and vertical 2D atlas neighbors are spatially adjacent in 3D). Guaranteed collision-free
//! 1-to-1 bijection in `O(N log N)` time with zero randomness.

use alloc::vec::Vec;

use super::math::{atan2_f32, isqrt_ceil, sqrt_f32};
use super::prune::compute_pos_bounds;
use super::Gaussian3D;

/// Result of Stage 2 conditional 2D spherical rank ordering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtlasLayout {
    /// 2D atlas width `W`.
    pub width: u32,
    /// 2D atlas height `H` (`W * H >= order.len()`).
    pub height: u32,
    /// Exact 1-to-1 permutation mapping atlas slot `row * W + col` (`0..N`) -> input splat index `0..N`.
    pub order: Vec<usize>,
}

/// Choose compact 2D atlas dimensions `(width, height)` with `width * height >= count`.
///
/// For `count >= 256`, `width` is rounded up to a multiple of `16` (giving exact squares
/// such as `128x128` for `16,384` and `256x256` for `65,536` while keeping padding low
/// for non-square counts).
pub fn choose_atlas_dimensions(count: usize) -> (u32, u32) {
    if count == 0 {
        return (0, 0);
    }
    let n = count as u32;
    let s = isqrt_ceil(n);
    let width = if n >= 256 {
        s.div_ceil(16) * 16
    } else {
        s.max(1)
    };
    let height = n.div_ceil(width);
    (width, height)
}

#[derive(Clone, Copy)]
struct SphericalKey {
    /// Monotone key for polar angle `theta = acos(dz / r)`: `-cos(theta)` in `[-1, +1]`.
    /// Sorting ascending orders strictly from north pole (`theta = 0`) to south pole (`theta = pi`).
    neg_cos_theta: f32,
    /// Azimuth `phi = atan2(dy, dx)` in `[-pi, +pi]`.
    phi: f32,
    /// Radial distance `r` from object center in metres.
    radius: f32,
    /// Deterministic original splat index tie-breaker.
    index: u32,
}

/// Stage 2: Deterministic spherical sort-based conditional 2D rank ordering.
///
/// Produces a guaranteed collision-free 1-to-1 bijection between `0..splats.len()` and
/// row-major 2D atlas coordinates `(row, col)` with `row = slot / width`, `col = slot % width`.
pub fn spherical_sort_2d(splats: &[Gaussian3D]) -> AtlasLayout {
    let n = splats.len();
    if n == 0 {
        return AtlasLayout {
            width: 0,
            height: 0,
            order: Vec::new(),
        };
    }

    let (width, height) = choose_atlas_dimensions(n);
    let (lo, hi) = compute_pos_bounds(splats);
    let cx = 0.5 * (lo[0] + hi[0]);
    let cy = 0.5 * (lo[1] + hi[1]);
    let cz = 0.5 * (lo[2] + hi[2]);

    let mut keys = Vec::with_capacity(n);
    for (i, s) in splats.iter().enumerate() {
        let dx = if s.pos[0].is_finite() { s.pos[0] - cx } else { 0.0 };
        let dy = if s.pos[1].is_finite() { s.pos[1] - cy } else { 0.0 };
        let dz = if s.pos[2].is_finite() { s.pos[2] - cz } else { 0.0 };
        let r2 = dx * dx + dy * dy + dz * dz;
        let radius = sqrt_f32(r2);
        let neg_cos_theta = if radius > 1e-12 {
            -(dz / radius).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let phi = atan2_f32(dy, dx);
        keys.push(SphericalKey {
            neg_cos_theta,
            phi,
            radius,
            index: i as u32,
        });
    }

    // Step 1: Partition into H latitudinal bands by polar angle theta (tie-break r, index).
    keys.sort_unstable_by(|a, b| {
        a.neg_cos_theta
            .total_cmp(&b.neg_cos_theta)
            .then_with(|| a.radius.total_cmp(&b.radius))
            .then_with(|| a.index.cmp(&b.index))
    });

    // Step 2: Within each latitudinal band of width W, sort smoothly by azimuth phi ascending
    // so every column forms a coherent meridian across adjacent rows (maximizing 2D MED/Paeth
    // vertical + horizontal spatial correlation).
    let w = width as usize;
    for band in keys.chunks_mut(w) {
        band.sort_unstable_by(|a, b| {
            a.phi
                .total_cmp(&b.phi)
                .then_with(|| a.radius.total_cmp(&b.radius))
                .then_with(|| a.index.cmp(&b.index))
        });
    }

    let order = keys.into_iter().map(|k| k.index as usize).collect();
    AtlasLayout {
        width,
        height,
        order,
    }
}
