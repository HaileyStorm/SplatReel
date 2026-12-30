//! Stage 1: Coarse-cell local-competition pruning (silhouette-preserving).
//!
//! Uses flat dense `G^3` counting/CSR prefix-sum buckets, a 1-cell zero-padded occupancy
//! grid for branchless 6-neighbor boundary detection, fast single-precision importance
//! scoring, deterministic water-filling, and `O(cell_len)` partial selection
//! (`select_nth_unstable_by`) per pruned cell.

use alloc::vec;
use alloc::vec::Vec;

use super::math::{fast_exp_f32, fast_sigmoid_f32, round_f32};
use super::{AtlasOptions, Gaussian3D};

/// Outcome of Stage 1 coarse-cell local-competition pruning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PruneResult {
    /// Original indices of surviving Gaussians (unique, strictly in `0..input.len()`).
    pub kept_indices: Vec<usize>,
    /// Number of occupied coarse cells in the `G^3` grid.
    pub occupied_cells: u32,
    /// Number of occupied exterior boundary coarse cells (`< 6` occupied 6-neighbors).
    pub boundary_cells_total: u32,
    /// Number of occupied exterior boundary coarse cells with `>= 1` surviving Gaussian.
    pub boundary_cells_retained: u32,
}

/// Compute axis-aligned bounding box `[min_xyz, max_xyz]` over non-empty `splats`.
pub(crate) fn compute_pos_bounds(splats: &[Gaussian3D]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for s in splats {
        for a in 0..3 {
            let v = if s.pos[a].is_finite() { s.pos[a] } else { 0.0 };
            if v < lo[a] {
                lo[a] = v;
            }
            if v > hi[a] {
                hi[a] = v;
            }
        }
    }
    for a in 0..3 {
        if !lo[a].is_finite() || !hi[a].is_finite() {
            lo[a] = 0.0;
            hi[a] = 0.0;
        }
    }
    (lo, hi)
}

#[inline(always)]
fn cell_coord_scaled(val: f32, lo: f32, scale_g: f32, g_max: usize) -> usize {
    if scale_g == 0.0 || !val.is_finite() {
        return 0;
    }
    let t = (val - lo) * scale_g;
    if t <= 0.0 {
        0
    } else {
        (t as usize).min(g_max)
    }
}

/// Branchless 6-neighbor boundary score using a 1-cell zero-padded occupancy grid (`p = g + 2`).
#[inline(always)]
fn padded_boundary_score(occ: &[u8], gx: usize, gy: usize, gz: usize, p: usize, p2: usize) -> f32 {
    let pid = (gz + 1) * p2 + (gy + 1) * p + (gx + 1);
    let occ_neighbors = u32::from(occ[pid - 1])
        + u32::from(occ[pid + 1])
        + u32::from(occ[pid - p])
        + u32::from(occ[pid + p])
        + u32::from(occ[pid - p2])
        + u32::from(occ[pid + p2]);
    ((6 - occ_neighbors) as f32) * (1.0 / 6.0)
}

#[inline(always)]
fn base_importance(s: &Gaussian3D) -> f32 {
    let alpha = fast_sigmoid_f32(s.opacity);
    let mean_log_s = ((s.scale[0] + s.scale[1] + s.scale[2]) * (1.0 / 3.0)).clamp(-20.0, 10.0);
    alpha * fast_exp_f32(mean_log_s)
}

/// Stage 1: Coarse-cell local-competition pruning with boundary retention and deterministic
/// water-filling to `target_count`.
pub fn prune_local_competition(splats: &[Gaussian3D], opts: &AtlasOptions) -> PruneResult {
    let n = splats.len();
    if n == 0 {
        return PruneResult {
            kept_indices: Vec::new(),
            occupied_cells: 0,
            boundary_cells_total: 0,
            boundary_cells_retained: 0,
        };
    }

    let g = opts.grid_resolution.clamp(4, 64) as usize;
    let g_max = g - 1;
    let g2 = g * g;
    let g3 = g2 * g;
    let p = g + 2;
    let p2 = p * p;
    let p3 = p2 * p;

    let target = match opts.target_splats {
        Some(t) => (t as usize).clamp(1, n),
        None => {
            let ratio = opts.retention_ratio.clamp(0.0, 1.0);
            if ratio >= 1.0 {
                n
            } else {
                (round_f32((n as f32) * ratio) as usize).clamp(1, n)
            }
        }
    };

    let (lo, hi) = compute_pos_bounds(splats);
    let gf = g as f32;
    let scale_g = [
        if hi[0] > lo[0] { gf / (hi[0] - lo[0]) } else { 0.0 },
        if hi[1] > lo[1] { gf / (hi[1] - lo[1]) } else { 0.0 },
        if hi[2] > lo[2] { gf / (hi[2] - lo[2]) } else { 0.0 },
    ];

    // Pass 1: count splats per coarse cell and mark zero-padded occupancy grid.
    let mut cell_of = Vec::with_capacity(n);
    let mut counts = vec![0u32; g3];
    let mut occ = vec![0u8; p3];
    let mut active_cells: Vec<u32> = Vec::with_capacity(g2.min(n));

    for s in splats {
        let cx = cell_coord_scaled(s.pos[0], lo[0], scale_g[0], g_max);
        let cy = cell_coord_scaled(s.pos[1], lo[1], scale_g[1], g_max);
        let cz = cell_coord_scaled(s.pos[2], lo[2], scale_g[2], g_max);
        let cid = cz * g2 + cy * g + cx;
        cell_of.push(cid as u32);
        let prev = counts[cid];
        counts[cid] = prev + 1;
        if prev == 0 {
            active_cells.push(cid as u32);
            occ[(cz + 1) * p2 + (cy + 1) * p + (cx + 1)] = 1;
        }
    }

    // Sort active cell IDs into canonical (cz, cy, cx) order for determinism.
    active_cells.sort_unstable();
    let num_occ = active_cells.len();

    // Pass 2: branchless 6-neighbor boundary scores over occupied cells only.
    let mut active_id_of = vec![u32::MAX; g3];
    let mut bscores = Vec::with_capacity(num_occ);
    let mut boundary_total = 0u32;

    for (aid, &cid_u32) in active_cells.iter().enumerate() {
        let cid = cid_u32 as usize;
        active_id_of[cid] = aid as u32;
        let cz = cid / g2;
        let rem_z = cid - cz * g2;
        let cy = rem_z / g;
        let cx = rem_z - cy * g;
        let b = padded_boundary_score(&occ, cx, cy, cz, p, p2);
        if b > 0.0 {
            boundary_total += 1;
        }
        bscores.push(b);
    }

    // Fast path when no pruning is requested: keep every splat deterministically.
    if target >= n {
        return PruneResult {
            kept_indices: (0..n).collect(),
            occupied_cells: num_occ as u32,
            boundary_cells_total: boundary_total,
            boundary_cells_retained: boundary_total,
        };
    }

    // Pass 3: CSR prefix-sum bucket scatter of (score, idx) into occupied cells (zero per-cell allocs).
    let mut offsets = vec![0usize; num_occ + 1];
    for (aid, &cid_u32) in active_cells.iter().enumerate() {
        offsets[aid + 1] = offsets[aid] + counts[cid_u32 as usize] as usize;
    }
    let mut cursor = offsets[..num_occ].to_vec();
    let mut members: Vec<(f32, u32)> = vec![(0.0, 0); n];
    let sw = opts.silhouette_weight.max(0.0);

    for (i, s) in splats.iter().enumerate() {
        let aid = active_id_of[cell_of[i] as usize] as usize;
        let score = base_importance(s) * (1.0 + sw * bscores[aid]);
        let pos = cursor[aid];
        members[pos] = (score, i as u32);
        cursor[aid] = pos + 1;
    }

    // Pass 4: guaranteed boundary floor + deterministic proportional water-filling BEFORE sorting.
    let mut keep = vec![0usize; num_occ];
    let mut allocated = 0usize;
    let min_b = opts.min_per_boundary_cell.max(1) as usize;

    let boundary_aids: Vec<usize> = (0..num_occ).filter(|&a| bscores[a] > 0.0).collect();
    let total_min_b: usize = boundary_aids
        .iter()
        .map(|&a| (offsets[a + 1] - offsets[a]).min(min_b))
        .sum();

    if total_min_b <= target {
        for &a in &boundary_aids {
            let cap = offsets[a + 1] - offsets[a];
            let grant = cap.min(min_b);
            keep[a] = grant;
            allocated += grant;
        }
    } else {
        // Budget tighter than total boundary cells: rank boundary cells by their max splat score.
        let mut cell_max: Vec<(f32, usize)> = boundary_aids
            .iter()
            .map(|&a| {
                let mut best = f32::NEG_INFINITY;
                for &(sc, _) in &members[offsets[a]..offsets[a + 1]] {
                    if sc > best {
                        best = sc;
                    }
                }
                (best, a)
            })
            .collect();
        cell_max.sort_unstable_by(|x, y| {
            y.0.total_cmp(&x.0)
                .then_with(|| active_cells[x.1].cmp(&active_cells[y.1]))
        });
        for &(_, a) in cell_max.iter().take(target) {
            keep[a] = 1;
            allocated += 1;
        }
    }

    let mut rem = target.saturating_sub(allocated);
    while rem > 0 {
        let mut total_slack = 0usize;
        let mut total_weight = 0.0f64;
        for a in 0..num_occ {
            let cap = offsets[a + 1] - offsets[a];
            let slack = cap - keep[a];
            if slack > 0 {
                total_slack += slack;
                total_weight += (slack as f64) * (1.0 + f64::from(sw * bscores[a]));
            }
        }
        if total_slack == 0 {
            break;
        }
        if rem >= total_slack {
            for a in 0..num_occ {
                keep[a] = offsets[a + 1] - offsets[a];
            }
            break;
        }

        let mut added = 0usize;
        if total_weight > 0.0 {
            let rem_f = rem as f64;
            let inv_w = rem_f / total_weight;
            for a in 0..num_occ {
                let cap = offsets[a + 1] - offsets[a];
                let slack = cap - keep[a];
                if slack > 0 {
                    let w = (slack as f64) * (1.0 + f64::from(sw * bscores[a]));
                    let grant = ((w * inv_w) as usize).min(slack);
                    keep[a] += grant;
                    added += grant;
                }
            }
        }
        rem -= added;

        if added == 0 {
            // Distribute final remainder (< active cells) deterministically by weighted slack & cell id.
            let mut candidates: Vec<(f64, usize)> = Vec::new();
            for a in 0..num_occ {
                let cap = offsets[a + 1] - offsets[a];
                let slack = cap - keep[a];
                if slack > 0 {
                    let w = (slack as f64) * (1.0 + f64::from(sw * bscores[a]));
                    candidates.push((w, a));
                }
            }
            candidates.sort_unstable_by(|x, y| {
                y.0.total_cmp(&x.0)
                    .then_with(|| active_cells[x.1].cmp(&active_cells[y.1]))
            });
            for &(_, a) in candidates.iter().take(rem) {
                keep[a] += 1;
            }
            break;
        }
    }

    // Pass 5: O(cell_len) partial selection only on cells where 0 < keep[a] < cap, then gather.
    let mut kept_indices = Vec::with_capacity(target);
    let mut boundary_retained = 0u32;
    for a in 0..num_occ {
        let k = keep[a];
        if k == 0 {
            continue;
        }
        if bscores[a] > 0.0 {
            boundary_retained += 1;
        }
        let slice = &mut members[offsets[a]..offsets[a + 1]];
        if k < slice.len() {
            slice.select_nth_unstable_by(k - 1, |x, y| {
                y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1))
            });
        }
        for &(_, orig_idx) in &slice[..k] {
            kept_indices.push(orig_idx as usize);
        }
    }
    kept_indices.sort_unstable();

    PruneResult {
        kept_indices,
        occupied_cells: num_occ as u32,
        boundary_cells_total: boundary_total,
        boundary_cells_retained: boundary_retained,
    }
}

/// Baseline global top-k opacity pruning (for silhouette retention A/B verification).
pub fn prune_global_top_k_opacity(splats: &[Gaussian3D], target_count: usize) -> Vec<usize> {
    let n = splats.len();
    let k = target_count.min(n);
    if k == 0 {
        return Vec::new();
    }
    let mut ranked: Vec<(f32, u32)> = splats
        .iter()
        .enumerate()
        .map(|(i, s)| (s.opacity, i as u32))
        .collect();
    if k < n {
        ranked.select_nth_unstable_by(k - 1, |a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });
    }
    let mut out: Vec<usize> = ranked[..k].iter().map(|&(_, i)| i as usize).collect();
    out.sort_unstable();
    out
}

/// Evaluate `(retained_boundary_cells, total_boundary_cells)` on a `grid_resolution^3` coarse grid
/// for any candidate subset `kept_indices` of `all_splats`.
pub fn evaluate_boundary_retention(
    all_splats: &[Gaussian3D],
    kept_indices: &[usize],
    grid_resolution: u32,
) -> (u32, u32) {
    if all_splats.is_empty() {
        return (0, 0);
    }
    let g = grid_resolution.clamp(4, 64) as usize;
    let g_max = g - 1;
    let g2 = g * g;
    let g3 = g2 * g;
    let p = g + 2;
    let p2 = p * p;
    let p3 = p2 * p;
    let (lo, hi) = compute_pos_bounds(all_splats);
    let gf = g as f32;
    let scale_g = [
        if hi[0] > lo[0] { gf / (hi[0] - lo[0]) } else { 0.0 },
        if hi[1] > lo[1] { gf / (hi[1] - lo[1]) } else { 0.0 },
        if hi[2] > lo[2] { gf / (hi[2] - lo[2]) } else { 0.0 },
    ];

    let mut occ = vec![0u8; p3];
    for s in all_splats {
        let cx = cell_coord_scaled(s.pos[0], lo[0], scale_g[0], g_max);
        let cy = cell_coord_scaled(s.pos[1], lo[1], scale_g[1], g_max);
        let cz = cell_coord_scaled(s.pos[2], lo[2], scale_g[2], g_max);
        occ[(cz + 1) * p2 + (cy + 1) * p + (cx + 1)] = 1;
    }

    let mut kept_occ = vec![false; g3];
    for &idx in kept_indices {
        if let Some(s) = all_splats.get(idx) {
            let cx = cell_coord_scaled(s.pos[0], lo[0], scale_g[0], g_max);
            let cy = cell_coord_scaled(s.pos[1], lo[1], scale_g[1], g_max);
            let cz = cell_coord_scaled(s.pos[2], lo[2], scale_g[2], g_max);
            kept_occ[cz * g2 + cy * g + cx] = true;
        }
    }

    let mut total_b = 0u32;
    let mut kept_b = 0u32;
    for cz in 0..g {
        for cy in 0..g {
            for cx in 0..g {
                let pid = (cz + 1) * p2 + (cy + 1) * p + (cx + 1);
                if occ[pid] != 0 && padded_boundary_score(&occ, cx, cy, cz, p, p2) > 0.0 {
                    total_b += 1;
                    if kept_occ[cz * g2 + cy * g + cx] {
                        kept_b += 1;
                    }
                }
            }
        }
    }
    (kept_b, total_b)
}
