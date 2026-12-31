//! Optional single-view RGBA fitting. No tracker or model is required. This
//! step is approximate. The resulting registered records are lossless inputs
//! to any SplatReel writer, including the ordinary CPU writer.
use crate::{
    error::{check, Result},
    Point, MAX_RECORDS,
};
use alloc::{vec, vec::Vec};

/// Optional detail guides. Empty slices disable individual inputs. Where
/// guides overlap, use the strongest request. Colors and alpha still come
/// entirely from the current image.
#[derive(Clone, Copy, Default)]
pub struct FitGuides<'a> {
    /// Triples of pixel x, pixel y and uncertainty in crop widths.
    pub landmarks: &'a [f32],
    /// Fine footprints in a registered 16-byte drawing on the same grid.
    pub reference: &'a [u8],
    /// One byte per pixel. Values 64–191 request finer cells and
    /// 192–255 request the same detail as a confident landmark.
    pub focus: &'a [u8],
}

/// Fit a complete RGBA8 image to registered, screen-aligned splats. Coordinates
/// are Q12.4. All splats share a single depth. Invisible images still produce
/// one transparent record, so missing detections never remove timeline rows.
pub fn fit_rgba(width: u32, height: u32, rgba: &[u8], guides: FitGuides<'_>) -> Result<Vec<u8>> {
    fit_cells(width, height, rgba, guides, &[])
}

fn fit_cells(
    width: u32,
    height: u32,
    rgba: &[u8],
    guides: FitGuides<'_>,
    depth: &[u16],
) -> Result<Vec<u8>> {
    let FitGuides {
        landmarks,
        reference,
        focus,
    } = guides;
    check(
        (1..=4096).contains(&width) && (1..=4096).contains(&height),
        "Invalid fitting grid",
    )?;
    let (w, h) = (width as usize, height as usize);
    check(
        focus.is_empty() || focus.len() == w * h,
        "Expected a full-size focus map",
    )?;
    check(rgba.len() == w * h * 4, "Expected a packed RGBA8 image")?;
    check(
        landmarks.len().is_multiple_of(3) && landmarks.len() <= 3 * 4096,
        "Invalid landmark count",
    )?;
    check(
        reference.len().is_multiple_of(16) && reference.len() / 16 <= MAX_RECORDS as usize,
        "Invalid reference size",
    )?;
    let pitch = w.div_ceil(2);
    let mut detail = vec![0; pitch * h.div_ceil(2)];
    for r in reference.chunks_exact(16) {
        let p = Point::from_le_bytes(r.try_into().unwrap());
        let (x, y) = (usize::from(p.x) / 16, usize::from(p.y) / 16);
        check(
            x < w.next_multiple_of(8) && y < h.next_multiple_of(8),
            "Reference is outside the fitting grid",
        )?;
        if p.a > 0 && p.major <= 40 && x < w && y < h {
            detail[y / 2 * pitch + x / 2] = 1;
        }
    }
    for (y, row) in focus.chunks_exact(w).enumerate() {
        let dst = &mut detail[y / 2 * pitch..][..pitch];
        for (cell, pixels) in dst.iter_mut().zip(row.chunks(2)) {
            let weight = pixels[0].max(*pixels.get(1).unwrap_or(&0));
            *cell = (*cell).max(((u16::from(weight) + 64) >> 7) as u8);
        }
    }
    let radius = (w.min(h) / 96).clamp(2, 10);
    for p in landmarks.chunks_exact(3) {
        check(
            p.iter().all(|v| v.is_finite()) && p[2] >= 0.,
            "Invalid landmark",
        )?;
        if p[2] > 0.018 || p[0] < 0. || p[1] < 0. || p[0] >= width as f32 || p[1] >= height as f32 {
            continue;
        }
        let (x, y) = (p[0] as usize, p[1] as usize);
        let left = x.saturating_sub(radius) / 2;
        let right = (x + radius).min(w - 1) / 2;
        for row in y.saturating_sub(radius) / 2..=(y + radius).min(h - 1) / 2 {
            detail[row * pitch + left..=row * pitch + right].fill(2);
        }
    }
    let mut fitter = Fitter {
        rgba,
        depth,
        detail,
        w,
        h,
        pitch,
        min_side: 1,
        records: Vec::new(),
    };
    // Preserve detail in large but simple images. Retry only if the actual
    // output exceeds the format budget. At side 4 even a 4096² grid fits.
    loop {
        let mut complete = true;
        'tiles: for y in (0..h).step_by(8) {
            for x in (0..w).step_by(8) {
                if !fitter.cell(x, y, 8) {
                    complete = false;
                    break 'tiles;
                }
            }
        }
        if complete {
            break;
        }
        fitter.records.clear();
        fitter.min_side *= 2;
    }
    if fitter.records.is_empty() {
        fitter.emit(0, 0, 1, [0; 4]);
    }
    Ok(fitter.records)
}

struct Fitter<'a> {
    rgba: &'a [u8],
    depth: &'a [u16],
    detail: Vec<u8>,
    w: usize,
    h: usize,
    pitch: usize,
    min_side: usize,
    records: Vec<u8>,
}

impl Fitter<'_> {
    // Even a uniform-color tile can straddle two objects. Keep the two
    // depths separate while the drawing has enough room for finer cells.
    fn depth_edge(&self, x: usize, y: usize, side: usize) -> bool {
        let mut low = u16::MAX;
        let mut high = 0;
        for j in y..y + side {
            let start = j * self.w + x;
            for &value in &self.depth[start..start + side] {
                low = low.min(value);
                high = high.max(value);
            }
            if high - low > (low / 64).max(1) {
                return true;
            }
        }
        false
    }

    fn cell(&mut self, x: usize, y: usize, side: usize) -> bool {
        if x >= self.w || y >= self.h {
            return true;
        }
        if side == 1 {
            let i = (y * self.w + x) * 4;
            let color = self.rgba[i..i + 4].try_into().unwrap();
            return self.rgba[i + 3] == 0 || self.emit(x, y, 1, color);
        }
        let right = (x + side).min(self.w);
        let bottom = (y + side).min(self.h);
        let mut lo = [255u8; 4];
        let mut hi = [0u8; 4];
        let mut sum = [0u32; 4];
        for j in y..bottom {
            let row = &self.rgba[4 * (j * self.w + x)..4 * (j * self.w + right)];
            for p in row.chunks_exact(4) {
                let a = u32::from(p[3]);
                for c in 0..3 {
                    sum[c] += u32::from(p[c]) * a;
                    lo[c] = lo[c].min(p[c]);
                    hi[c] = hi[c].max(p[c]);
                }
                sum[3] += a;
                lo[3] = lo[3].min(p[3]);
                hi[3] = hi[3].max(p[3]);
            }
        }
        if sum[3] == 0 {
            return true;
        }
        if side > self.min_side {
            let mut level = 0;
            for j in y / 2..bottom.div_ceil(2) {
                for &v in &self.detail[j * self.pitch + x / 2..j * self.pitch + right.div_ceil(2)] {
                    level = level.max(v);
                }
            }
            let limit = match side {
                8 => 14,
                4 => 20,
                _ => 28,
            } >> level;
            if right - x != side
                || bottom - y != side
                || hi[3] - lo[3] > 15
                || (0..3).any(|i| hi[i] - lo[i] > limit)
                || (!self.depth.is_empty() && self.depth_edge(x, y, side))
            {
                let q = side / 2;
                // Morton order inside raster-ordered tiles.
                return self.cell(x, y, q)
                    && self.cell(x + q, y, q)
                    && self.cell(x, y + q, q)
                    && self.cell(x + q, y + q, q);
            }
        }
        let n = ((right - x) * (bottom - y)) as u32;
        let rgb = |i: usize| ((sum[i] + sum[3] / 2) / sum[3]) as u8;
        self.emit(
            x,
            y,
            side,
            [rgb(0), rgb(1), rgb(2), ((sum[3] + n / 2) / n) as u8],
        )
    }

    fn emit(&mut self, x: usize, y: usize, side: usize, [r, g, b, a]: [u8; 4]) -> bool {
        if self.records.len() == MAX_RECORDS as usize * 16 {
            return false;
        }
        let p = Point {
            x: (x * 16 + 8 * side) as u16,
            y: (y * 16 + 8 * side) as u16,
            z: 32768,
            dx: 128,
            dy: 128,
            major: (20 * side) as u8,
            minor: (19 * side) as u8,
            angle: 128,
            thickness: 5,
            r,
            g,
            b,
            a,
        };
        let mut bytes = [0; 16];
        p.write_le_bytes(&mut bytes);
        self.records.extend_from_slice(&bytes);
        true
    }
}

// Refine the visible outline without a segmentation model. The middle of
// each well-supported row seeds the subject. Pixels beyond the landmarks'
// footprints seed the background. Propagate both distances on the depth
// grid, charging more to cross a color edge. A sparse or flat fallback grid
// without both sets of seeds retains the original coverage.
fn trim_outline(grid: &mut [[f32; 3]], cols: usize, rgba: &[u8], w: usize, h: usize) {
    const FAR: f32 = 1e8;
    let mut distance = vec![[FAR; 2]; grid.len()];
    let (mut outside, mut inside) = (false, false);
    for (row, line) in grid.chunks_exact(cols).zip(distance.chunks_exact_mut(cols)) {
        let left = row.iter().position(|g| g[0] >= 2.);
        let right = row.iter().rposition(|g| g[0] >= 2.);
        let inset = right
            .unwrap_or(0)
            .saturating_sub(left.unwrap_or(0))
            .div_ceil(5);
        for (i, (g, d)) in row.iter().zip(line).enumerate() {
            if g[0] < 0.03 {
                d[0] = 0.;
                outside = true;
            } else if left.is_some_and(|x| i >= x + inset) && right.is_some_and(|x| i + inset <= x)
            {
                d[1] = 0.;
                inside = true;
            }
        }
    }
    if !inside || !outside {
        return;
    }
    let mut colors = Vec::with_capacity(grid.len());
    for i in 0..grid.len() {
        let x = ((i % cols) * 4).min(w - 1);
        let y = ((i / cols) * 4).min(h - 1);
        let mut value = [0f32; 3];
        let mut n = 0.;
        for v in y.saturating_sub(2)..(y + 2).min(h) {
            for u in x.saturating_sub(2)..(x + 2).min(w) {
                let start = 4 * (v * w + u);
                for k in 0..3 {
                    value[k] += rgba[start + k] as f32;
                }
                n += 1.;
            }
        }
        colors.push(value.map(|x| x / n));
    }
    let mut relax = |i: usize, j: usize| {
        let sq = |x: f32| x * x;
        let a = colors[i];
        let b = colors[j];
        let edge = 1. + ((sq(a[0] - b[0]) + sq(a[1] - b[1]) + sq(a[2] - b[2])) / 432.).min(100.);
        let neighbor = distance[j];
        for (current, other) in distance[i].iter_mut().zip(neighbor) {
            *current = current.min(other + edge);
        }
    };
    for _ in 0..2 {
        for i in 0..grid.len() {
            if i >= cols {
                relax(i, i - cols);
            }
            if i % cols != 0 {
                relax(i, i - 1);
            }
        }
        for i in (0..grid.len()).rev() {
            if i + cols < grid.len() {
                relax(i, i + cols);
            }
            if i % cols != cols - 1 {
                relax(i, i + 1);
            }
        }
    }
    for (g, [background, subject]) in grid.iter_mut().zip(distance) {
        let score = background / (background + subject);
        g[0] = g[0].min(0.25) * ((score - 0.38) * 5.).clamp(0., 1.);
    }
}

/// Project adaptive color cells onto a sparse 729-point camera-space head.
/// Accumulate smooth depth samples on a four-pixel grid, with compact radial
/// support per landmark. Unobserved parts of the frame are left out. The
/// result estimates the visible surface only; it contains no triangles.
pub fn fit_portrait(
    width: u32,
    height: u32,
    rgba: &[u8],
    head: &[u8],
    lens: [f32; 4],
) -> Result<Vec<u8>> {
    check(
        (1..=4096).contains(&width) && (1..=4096).contains(&height),
        "Invalid portrait grid",
    )?;
    check(
        rgba.len() == width as usize * height as usize * 4,
        "Expected a packed RGBA8 image",
    )?;
    check(head.len() == 729 * 32, "Expected 729 camera-space splats")?;
    let [fx, fy, cx, cy] = lens;
    check(
        lens.iter().all(|x| x.is_finite()) && fx > 0. && fy > 0.,
        "Expected fx, fy, cx, cy",
    )?;
    let cols = width.div_ceil(4) as usize + 1;
    let rows = height.div_ceil(4) as usize + 1;
    let mut grid = vec![[0f32; 3]; cols * rows];
    let mut markers = Vec::with_capacity(729 * 3);
    for b in head.chunks_exact(32) {
        let [x, y, z, sx, sy, sz] =
            core::array::from_fn(|i| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()));
        let u = fx * x / z + cx;
        let v = fy * y / z + cy;
        check(
            u.is_finite()
                && v.is_finite()
                && [z, sx, sy, sz].iter().all(|x| x.is_finite() && *x > 0.),
            "Invalid portrait splat",
        )?;
        if b[27] == 0 {
            continue;
        }
        markers.extend_from_slice(&[u, v, 0.]);
        let (x, y) = (u * 0.25, v * 0.25);
        // A compact cubic kernel avoids hard seams between landmarks.
        let r = (0.39 * (fx * sx + fy * sy) / z).clamp(1.8, 96.);
        // Favor the visible surface where projected front and back
        // samples overlap. Keep the coverage estimate independent.
        let q = (0.4 / z).clamp(0.01, 100.);
        let q2 = q * q;
        let visibility = q2 * q2 * q2;
        let inv = 1. / (r * r);
        let left = (x - r) as usize;
        let right = (x + r) as usize;
        let top = (y - r) as usize;
        let bottom = (y + r) as usize;
        for j in top..=bottom.min(rows - 1) {
            let dy = j as f32 - y;
            for i in left..=right.min(cols - 1) {
                let dx = i as f32 - x;
                let t = (1. - (dx * dx + dy * dy) * inv).max(0.);
                let w = t * t * t;
                grid[j * cols + i][0] += w;
                grid[j * cols + i][1] += w * visibility;
                grid[j * cols + i][2] += w * visibility * z;
            }
        }
    }
    if markers.is_empty() || rgba.chunks_exact(4).all(|p| p[3] == 0) {
        // Retain the timing on a missing detection or a transparent
        // source frame, even if an opaque reference is available.
        let mut blank = head[..32].to_vec();
        blank[27] = 0;
        return Ok(blank);
    }
    trim_outline(&mut grid, cols, rgba, width as usize, height as usize);
    // A small, normalized low-pass filter reduces discontinuities in
    // tilted previews, without blurring the source colors or alpha.
    let mut scratch = grid.clone();
    for step in [1, cols] {
        for row in 1..rows - 1 {
            for col in 1..cols - 1 {
                let i = row * cols + col;
                for c in [1, 2] {
                    scratch[i][c] =
                        (grid[i - step][c] + 2. * grid[i][c] + grid[i + step][c]) * 0.25;
                }
            }
        }
        core::mem::swap(&mut grid, &mut scratch);
    }
    let color = fit_rgba(
        width,
        height,
        rgba,
        FitGuides {
            landmarks: &markers,
            ..FitGuides::default()
        },
    )?;
    let mut records = Vec::new();
    for bytes in color.chunks_exact(16) {
        let p = Point::from_le_bytes(bytes.try_into().unwrap());
        let x = f32::from(p.x) / 16.;
        let y = f32::from(p.y) / 16.;
        let i = (x * 0.25) as usize;
        let j = (y * 0.25) as usize;
        let a = x * 0.25 - i as f32;
        let b = y * 0.25 - j as f32;
        let mut sum = [0.; 3];
        for (dy, wy) in [1. - b, b].into_iter().enumerate() {
            for (dx, wx) in [1. - a, a].into_iter().enumerate() {
                let g = grid[(j + dy).min(rows - 1) * cols + (i + dx).min(cols - 1)];
                sum[0] += g[0] * wx * wy;
                sum[1] += g[1] * wx * wy;
                sum[2] += g[2] * wx * wy;
            }
        }
        if sum[0] < 0.025 {
            continue;
        }
        let z = sum[2] / sum[1];
        let alpha = (f32::from(p.a) * (4. * sum[0]).min(1.) + 0.5) as u8;
        project_cell(&mut records, p, z, lens, alpha)?;
    }
    check(!records.is_empty(), "Portrait is outside the image")?;
    Ok(records)
}

/// Fit one visible surface from aligned RGBA and optical-axis depth in
/// millimetres. A disparity or distance-along-ray map must be converted
/// before calling. Camera-space output has the same 32-byte records as a
/// textured portrait. No model, depth or mask is required for playback.
pub fn fit_scene(
    width: u32,
    height: u32,
    rgba: &[u8],
    depth: &[u16],
    lens: [f32; 4],
    guides: FitGuides<'_>,
) -> Result<Vec<u8>> {
    check(
        (1..=4096).contains(&width) && (1..=4096).contains(&height),
        "Invalid scene grid",
    )?;
    check(
        lens.iter().all(|x| x.is_finite()) && lens[0] > 0. && lens[1] > 0.,
        "Expected fx, fy, cx, cy",
    )?;
    let (w, h) = (width as usize, height as usize);
    check(
        depth.len() == w * h && !depth.contains(&0),
        "Expected a full-size positive depth map",
    )?;
    let cells = fit_cells(width, height, rgba, guides, depth)?;
    let mut out = Vec::with_capacity(cells.len() * 2);
    for bytes in cells.chunks_exact(16) {
        let p = Point::from_le_bytes(bytes.try_into().unwrap());
        let side = usize::from(p.major) / 20;
        let x = usize::from(p.x) / 16 - side / 2;
        let y = usize::from(p.y) / 16 - side / 2;
        let right = (x + side).min(w);
        let bottom = (y + side).min(h);
        let mut sum = 0;
        for j in y..bottom {
            for &d in &depth[j * w + x..j * w + right] {
                sum += u32::from(d);
            }
        }
        let n = ((right - x) * (bottom - y)) as u32;
        let z = ((sum + n / 2) / n) as f32 / 1000.;
        project_cell(&mut out, p, z, lens, p.a)?;
    }
    Ok(out)
}

fn project_cell(out: &mut Vec<u8>, p: Point, z: f32, lens: [f32; 4], alpha: u8) -> Result<()> {
    let x = u32::from(p.x >> 3);
    let y = u32::from(p.y >> 3);
    let geometry = projection(x, y, z, lens)?;
    for value in geometry {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&[p.r, p.g, p.b, alpha, 255, 128, 128, 128]);
    Ok(())
}

// Shared by the fitter and the exact millimetre predictor. Keep the
// floating-point operation order identical across native and Wasm.
#[inline]
pub(super) fn projection(x: u32, y: u32, z: f32, [fx, fy, cx, cy]: [f32; 4]) -> Result<[f32; 6]> {
    let side = 1u32 << (x | 8).trailing_zeros();
    let x = x as f32 * 0.5;
    let y = y as f32 * 0.5;
    let radius = side as f32 * 0.55 * z / fx;
    let xyz = [(x - cx) * z / fx, (y - cy) * z / fy, z];
    let scale = [radius, radius * (fx / fy), radius * 0.4];
    check(
        xyz.iter().all(|v| v.is_finite())
            && z > 0.
            && scale.iter().all(|v| v.is_finite() && *v > 0.),
        "Invalid projected splat",
    )?;
    // The fit is approximate. Snap new positions to a binary grid
    // no coarser than 1/8 pixel at this depth, scales 32 times finer.
    // This avoids spending bytes on numerical noise. Existing input
    // records never pass through this fitter.
    let step = f32::from_bits((0.125 * z / fx.max(fy).max(1.)).to_bits() & 0x7f80_0000);
    let snap = |v: f32, quantum: f32| {
        let x = (v / quantum).round() * quantum;
        if x.is_finite() {
            x
        } else {
            v
        }
    };
    let [x, y, z] = xyz.map(|x| snap(x, step));
    let [a, b, c] = scale.map(|s| snap(s, step / 32.).max(step / 32.));
    Ok([x, y, z, a, b, c])
}
