//! Stage 1: Coarse-cell local-competition pruning (silhouette-preserving).
//!
//! Voxelizes normalized 3D object space into a `G x G x G` coarse grid, detects exterior
//! boundary cells (cells with `< 6` occupied 6-neighbors), ranks Gaussians locally within
//! each occupied cell by perceptual/geometric importance, guarantees at least
//! `min_per_boundary_cell` surviving splats in every occupied exterior cell when budget
//! allows, and distributes remaining budget via deterministic water-filling.

use alloc::vec;
use alloc::vec::Vec;

use super::math::{exp_f32, floor_f32, round_f32, sigmoid_f32};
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

#[inline]
fn cell_coord(val: f32, lo: f32, inv_span: f32, g: usize) -> usize {
    if inv_span == 0.0 || !val.is_finite() {
        return 0;
    }
    let t = ((val - lo) * inv_span).clamp(0.0, 1.0);
    let idx = floor_f32(t * (g as f32)) as isize;
    idx.clamp(0, (g - 1) as isize) as usize
}

#[inline]
fn boundary_score_for_cell(counts: &[u32], gx: usize, gy: usize, gz: usize, g: usize) -> f32 {
    let g2 = g * g;
    let mut occ_neighbors = 0u32;
    if gx > 0 && counts[gz * g2 + gy * g + (gx - 1)] != 0 {
        occ_neighbors += 1;
    }
    if gx + 1 < g && counts[gz * g2 + gy * g + (gx + 1)] != 0 {
        occ_neighbors += 1;
    }
    if gy > 0 && counts[gz * g2 + (gy - 1) * g + gx] != 0 {
        occ_neighbors += 1;
    }
    if gy + 1 < g && counts[gz * g2 + (gy + 1) * g + gx] != 0 {
        occ_neighbors += 1;
    }
    if gz > 0 && counts[(gz - 1) * g2 + gy * g + gx] != 0 {
        occ_neighbors += 1;
    }
    if gz + 1 < g && counts[(gz + 1) * g2 + gy * g + gx] != 0 {
        occ_neighbors += 1;
    }
    ((6 - occ_neighbors) as f32) / 6.0
}

#[inline]
fn base_importance(s: &Gaussian3D) -> f32 {
    let alpha = sigmoid_f32(s.opacity);
    let mean_log_s = ((s.scale[0] + s.scale[1] + s.scale[2]) / 3.0).clamp(-20.0, 10.0);
    let geo_scale = exp_f32(mean_log_s);
    alpha * geo_scale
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
    let g2 = g * g;
    let g3 = g2 * g;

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
    let inv_span = [
        if hi[0] > lo[0] { 1.0 / (hi[0] - lo[0]) } else { 0.0 },
        if hi[1] > lo[1] { 1.0 / (hi[1] - lo[1]) } else { 0.0 },
        if hi[2] > lo[2] { 1.0 / (hi[2] - lo[2]) } else { 0.0 },
    ];

    // Pass 1: count splats per coarse cell.
    let mut cell_of = Vec::with_capacity(n);
    let mut counts = vec![0u32; g3];
    for s in splats {
        let cx = cell_coord(s.pos[0], lo[0], inv_span[0], g);
        let cy = cell_coord(s.pos[1], lo[1], inv_span[1], g);
        let cz = cell_coord(s.pos[2], lo[2], inv_span[2], g);
        let cid = cz * g2 + cy * g + cx;
        cell_of.push(cid as u32);
        counts[cid] += 1;
    }

    // Pass 2: collect occupied cells and compute 6-neighbor boundary scores.
    let mut active_cells: Vec<usize> = Vec::new();
    let mut active_id_of = vec![u32::MAX; g3];
    let mut bscores: Vec<f32> = Vec::new();
    let mut boundary_total = 0u32;

    for cz in 0..g {
        for cy in 0..g {
            for cx in 0..g {
                let cid = cz * g2 + cy * g + cx;
                if counts[cid] != 0 {
                    let b = boundary_score_for_cell(&counts, cx, cy, cz, g);
                    if b > 0.0 {
                        boundary_total += 1;
                    }
                    active_id_of[cid] = active_cells.len() as u32;
                    active_cells.push(cid);
                    bscores.push(b);
                }
            }
        }
    }

    let num_occ = active_cells.len();

    // Fast path when no pruning is requested: keep every splat deterministically.
    if target >= n {
        return PruneResult {
            kept_indices: (0..n).collect(),
            occupied_cells: num_occ as u32,
            boundary_cells_total: boundary_total,
            boundary_cells_retained: boundary_total,
        };
    }

    // Pass 3: CSR bucket scatter of splats into occupied cells (O(N), zero per-cell Vec allocs).
    let mut offsets = vec![0usize; num_occ + 1];
    for (aid, &cid) in active_cells.iter().enumerate() {
        offsets[aid + 1] = offsets[aid] + counts[cid] as usize;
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

    // Pass 4: sort each cell's members locally by (score desc, original index asc).
    for aid in 0..num_occ {
        let slice = &mut members[offsets[aid]..offsets[aid + 1]];
        if slice.len() > 1 {
            slice.sort_unstable_by(|a, b| {
                b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
            });
        }
    }

    // Pass 5: guaranteed boundary floor + deterministic proportional water-filling.
    let mut keep = vec![0usize; num_occ];
    let mut allocated = 0usize;
    let min_b = opts.min_per_boundary_cell.max(1) as usize;

    // Step 5a: guarantee min_per_boundary_cell for exterior cells (if target allows).
    let mut boundary_aids: Vec<usize> = (0..num_occ).filter(|&a| bscores[a] > 0.0).collect();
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
        // Budget tighter than total boundary cells: rank boundary cells by top splat score desc.
        boundary_aids.sort_unstable_by(|&a, &b| {
            members[offsets[b]]
                .0
                .total_cmp(&members[offsets[a]].0)
                .then_with(|| active_cells[a].cmp(&active_cells[b]))
        });
        for &a in boundary_aids.iter().take(target) {
            keep[a] = 1;
            allocated += 1;
        }
    }

    // Step 5b: deterministic proportional water-filling for remaining budget.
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
            for a in 0..num_occ {
                let cap = offsets[a + 1] - offsets[a];
                let slack = cap - keep[a];
                if slack > 0 {
                    let w = (slack as f64) * (1.0 + f64::from(sw * bscores[a]));
                    let share = ((rem as f64) * w / total_weight) as usize;
                    let grant = share.min(slack);
                    keep[a] += grant;
                    added += grant;
                }
            }
        }
        rem -= added;

        if added == 0 {
            // Distribute final remainder (< active cells) to cells with highest next-splat score.
            let mut candidates: Vec<(f32, usize)> = Vec::new();
            for a in 0..num_occ {
                let cap = offsets[a + 1] - offsets[a];
                if keep[a] < cap {
                    let next_score = members[offsets[a] + keep[a]].0;
                    candidates.push((next_score, a));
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

    // Gather surviving indices and count retained boundary cells.
    let mut kept_indices = Vec::with_capacity(target);
    let mut boundary_retained = 0u32;
    for a in 0..num_occ {
        let k = keep[a];
        if k > 0 && bscores[a] > 0.0 {
            boundary_retained += 1;
        }
        for &(_, orig_idx) in &members[offsets[a]..offsets[a] + k] {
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
    let mut ranked: Vec<(f32, usize)> = splats
        .iter()
        .enumerate()
        .map(|(i, s)| (sigmoid_f32(s.opacity), i))
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut out: Vec<usize> = ranked.into_iter().take(k).map(|(_, i)| i).collect();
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
    let g2 = g * g;
    let g3 = g2 * g;
    let (lo, hi) = compute_pos_bounds(all_splats);
    let inv_span = [
        if hi[0] > lo[0] { 1.0 / (hi[0] - lo[0]) } else { 0.0 },
        if hi[1] > lo[1] { 1.0 / (hi[1] - lo[1]) } else { 0.0 },
        if hi[2] > lo[2] { 1.0 / (hi[2] - lo[2]) } else { 0.0 },
    ];

    let mut counts = vec![0u32; g3];
    for s in all_splats {
        let cx = cell_coord(s.pos[0], lo[0], inv_span[0], g);
        let cy = cell_coord(s.pos[1], lo[1], inv_span[1], g);
        let cz = cell_coord(s.pos[2], lo[2], inv_span[2], g);
        counts[cz * g2 + cy * g + cx] += 1;
    }

    let mut kept_occ = vec![false; g3];
    for &idx in kept_indices {
        if let Some(s) = all_splats.get(idx) {
            let cx = cell_coord(s.pos[0], lo[0], inv_span[0], g);
            let cy = cell_coord(s.pos[1], lo[1], inv_span[1], g);
            let cz = cell_coord(s.pos[2], lo[2], inv_span[2], g);
            kept_occ[cz * g2 + cy * g + cx] = true;
        }
    }

    let mut total_b = 0u32;
    let mut kept_b = 0u32;
    for cz in 0..g {
        for cy in 0..g {
            for cx in 0..g {
                let cid = cz * g2 + cy * g + cx;
                if counts[cid] != 0 && boundary_score_for_cell(&counts, cx, cy, cz, g) > 0.0 {
                    total_b += 1;
                    if kept_occ[cid] {
                        kept_b += 1;
                    }
                }
            }
        }
    }
    (kept_b, total_b)
}
