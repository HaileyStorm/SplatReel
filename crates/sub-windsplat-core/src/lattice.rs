use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use crate::codec::FrameEncoder;
use crate::error::{check, Result};
use crate::forest;
use crate::grid::{plane, scatter, unzig, zig, Frame, Grid, Point, Pose, Site};
use crate::rans::{self, distance8};
use crate::wire::{put_u32, read_u32, Options};

pub const PLANES: usize = 13;
pub const SIDE: u32 = 32;
pub const CONTOUR: u32 = 4;
pub const SURFACE: u32 = 8;

/// Zero-float integer LUT equivalent to `int(5.0 * log2(1.0 + distance8(i)) + 0.5)`.
const COST_LUT: [i32; 256] = [
    0, 5, 8, 10, 12, 13, 14, 15, 16, 17, 17, 18, 19, 19, 20, 20, 20, 21, 21, 22, 22, 22, 23, 23,
    23, 24, 24, 24, 24, 25, 25, 25, 25, 25, 26, 26, 26, 26, 26, 27, 27, 27, 27, 27, 27, 28, 28, 28,
    28, 28, 28, 29, 29, 29, 29, 29, 29, 29, 29, 30, 30, 30, 30, 30, 30, 30, 30, 30, 31, 31, 31, 31,
    31, 31, 31, 31, 31, 31, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 33, 33, 33, 33, 33, 33,
    33, 33, 33, 33, 33, 33, 33, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 35,
    35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 34, 34, 34, 34, 34, 34,
    34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 32,
    32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 31, 31, 31, 31, 31, 31, 31, 31, 31, 31, 30, 30, 30,
    30, 30, 30, 30, 30, 30, 29, 29, 29, 29, 29, 29, 29, 29, 28, 28, 28, 28, 28, 28, 27, 27, 27, 27,
    27, 27, 26, 26, 26, 26, 26, 25, 25, 25, 25, 25, 24, 24, 24, 24, 23, 23, 23, 22, 22, 22, 21, 21,
    20, 20, 20, 19, 19, 18, 17, 17, 16, 15, 14, 13, 12, 10, 8, 5,
];

#[inline(always)]
pub const fn kind(s: &Site, g: Grid) -> u32 {
    if s.id >= 4 * g.grid {
        4
    } else {
        s.id & 3
    }
}

#[inline(always)]
pub const fn area(ty: u32) -> u32 {
    1u32 << (ty * 2)
}

#[inline(always)]
pub const fn shift(ty: u32) -> u32 {
    if ty == 0 {
        0
    } else {
        3u32 << (2 * ty - 2)
    }
}

#[inline(always)]
pub const fn shape(s: &Site) -> u32 {
    let p = &s.p;
    (s.group as u32)
        | ((p.major as u32) << 8)
        | ((p.minor as u32) << 16)
        | ((p.thickness as u32) << 24)
}

#[inline(always)]
pub const fn halfway(a: u8, b: u8) -> u8 {
    let d = ((b as i32 - a as i32 + 128) & 255) - 128;
    (a as i32 + d / 2) as u8
}

#[inline(always)]
pub const fn nudge(a: u8, b: u8) -> u8 {
    let d = ((b as i32 - a as i32 + 128) & 255) - 128;
    (a as i32 + d / 3) as u8
}

/// Per-drawing, per-scale shape dictionary (max 256 unique shapes per scale).
#[derive(Clone, Debug, Default)]
pub struct ShapeBook {
    pub table: [Vec<u32>; 5],
    pub rank: [BTreeMap<u32, u32>; 5],
}

impl ShapeBook {
    pub fn build(&mut self, f: &[Site], grid: Grid) -> bool {
        for k in 0..5 {
            self.table[k].clear();
            self.rank[k].clear();
        }
        for s in f {
            let h = &mut self.rank[kind(s, grid) as usize];
            *h.entry(shape(s)).or_insert(0) += 1;
            if h.len() > 256 {
                return false;
            }
        }
        for k in 0..5 {
            let m = &mut self.rank[k];
            let a = &mut self.table[k];
            a.reserve(m.len());
            for &sh in m.keys() {
                a.push(sh);
            }
            a.sort_by(|l, r| {
                let fl = m[l];
                let fr = m[r];
                fr.cmp(&fl).then_with(|| l.cmp(r))
            });
            for (i, &sh) in a.iter().enumerate() {
                m.insert(sh, i as u32);
            }
        }
        true
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Pixel {
    pub leaf: u32,
    pub ink: u32,
}

/// Sparse 8x8 tile occupancy index into a sorted frame slice (1-based indices).
pub struct Lookup {
    pub g: Grid,
    pub tiles: Vec<u32>,
    pub raster: Vec<Pixel>,
}

impl Lookup {
    pub fn new(grid: Grid, f: &[Site]) -> Self {
        let mut l = Self {
            g: grid,
            tiles: Vec::new(),
            raster: Vec::new(),
        };
        l.reset(f);
        l
    }

    pub fn reset(&mut self, f: &[Site]) {
        self.tiles.clear();
        self.tiles.resize((self.g.grid / 64) as usize, 0);
        let mut count = 0u32;
        let tile_cols = (self.g.width / 8) as usize;
        for s in f {
            let idx = (s.p.y as usize / 128) * tile_cols + (s.p.x as usize / 128);
            if self.tiles[idx] == 0 {
                self.tiles[idx] = 1 + count * 64;
                count += 1;
            }
        }
        let need = (count * 64 + 1) as usize;
        if need > self.raster.capacity() {
            let cap = (self.g.grid as usize + 1).min(need + need / 3);
            self.raster.reserve(cap - self.raster.len());
        }
        self.raster.clear();
        self.raster.resize(need, Pixel::default());
    }

    #[inline(always)]
    pub fn offset(&self, x: u32, y: u32) -> usize {
        let t = self.tiles[((y >> 3) * (self.g.width >> 3) + (x >> 3)) as usize];
        if t != 0 {
            (t + ((y & 7) << 3) + (x & 7)) as usize
        } else {
            0
        }
    }

    #[inline(always)]
    pub fn add(&mut self, f: &[Site], i: usize) {
        let s = &f[i];
        let k = kind(s, self.g);
        let x = u32::from(s.p.x / 16);
        let y = u32::from(s.p.y / 16);
        let val = (i + 1) as u32;
        if k == 4 {
            let at = self.offset(x, y);
            self.raster[at].ink = val;
            return;
        }
        let len = 1u32 << k;
        let at = self.offset(x & !(len - 1), y & !(len - 1));
        if len == 1 {
            self.raster[at].leaf = val;
            return;
        }
        if len == 2 {
            self.raster[at].leaf = val;
            self.raster[at + 1].leaf = val;
            self.raster[at + 8].leaf = val;
            self.raster[at + 9].leaf = val;
            return;
        }
        let len_u = len as usize;
        for y0 in 0..len_u {
            for x0 in 0..len_u {
                self.raster[at + y0 * 8 + x0].leaf = val;
            }
        }
    }

    #[inline(always)]
    pub fn find_idx(&self, x: i32, y: i32, ink: bool) -> Option<usize> {
        if (x as u32) >= self.g.width || (y as u32) >= self.g.height {
            return None;
        }
        let a = self.raster[self.offset(x as u32, y as u32)];
        let i = if ink { a.ink } else { a.leaf };
        if i != 0 {
            Some((i - 1) as usize)
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn find<'a>(&self, f: &'a [Site], x: i32, y: i32, ink: bool) -> Option<&'a Site> {
        self.find_idx(x, y, ink).map(|idx| &f[idx])
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Prediction {
    pub z: u16,
    pub dx: u8,
    pub dy: u8,
    pub angle: u8,
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

#[inline(always)]
fn local(p: &Point, last: &Point, parent: Option<&Site>) -> Prediction {
    let mut src = last;
    if let Some(par) = parent {
        let dist = |q: &Point| {
            (i32::from(p.x) - i32::from(q.x)).abs() + (i32::from(p.y) - i32::from(q.y)).abs()
        };
        if dist(&par.p) <= dist(last) {
            src = &par.p;
        }
    }
    Prediction {
        z: plane(p, src),
        dx: src.dx,
        dy: src.dy,
        angle: 0,
        r: last.r,
        g: last.g,
        b: last.b,
    }
}

#[inline(always)]
pub fn spatial_tap<const LAYER: i32>(
    f: &[Site],
    last: &Point,
    lookup: &mut Lookup,
    i: usize,
) -> Prediction {
    let s = &f[i];
    let p = &s.p;
    let x = i32::from(p.x / 16);
    let y = i32::from(p.y / 16);
    let k = kind(s, lookup.g);
    let ink = if LAYER < 0 { k == 4 } else { LAYER == 1 };
    let stride = if ink { 1i32 } else { 1i32 << k };
    let parent = if ink {
        lookup.find(f, x, y, false)
    } else {
        None
    };
    let mut pred = local(p, last, parent);
    let left = lookup.find(f, x - stride, y, ink);
    let top = lookup.find(f, x, y - stride, ink);
    if let (Some(l), Some(t)) = (left, top) {
        pred.r = halfway(l.p.r, t.p.r);
        pred.b = halfway(l.p.b, t.p.b);
        pred.g = ((i32::from(l.p.g) + i32::from(t.p.g)) / 2) as u8;
    } else if let Some(q) = left.or(top) {
        pred.r = q.p.r;
        pred.b = q.p.b;
        pred.g = q.p.g;
    }
    if let Some(par) = parent {
        pred.r = nudge(pred.r, par.p.r);
        pred.g = (i32::from(pred.g) + (i32::from(par.p.g) - i32::from(pred.g)) / 3) as u8;
        pred.b = nudge(pred.b, par.p.b);
    }
    if !ink {
        if let Some(q) = left.or(top) {
            pred.angle = q.p.angle;
        }
        if let (Some(l), Some(t)) = (left, top) {
            if distance8(i32::from(l.p.angle) - i32::from(t.p.angle)) < 50 {
                pred.angle = halfway(l.p.angle, t.p.angle);
            }
        }
    }
    if ink {
        let at = lookup.offset(x as u32, y as u32);
        lookup.raster[at].ink = (i + 1) as u32;
    } else {
        lookup.add(f, i);
    }
    pred
}

/// Prepared intra lattice planes and spatial predictions for a drawing.
#[derive(Clone, Debug)]
pub struct Layout {
    pub grid: Grid,
    pub n: usize,
    pub split: usize,
    pub book: ShapeBook,
    pub raw: Vec<u8>,
    pub guesses: Vec<Prediction>,
}

impl Layout {
    pub fn new(grid: Grid, n: usize) -> Self {
        Self {
            grid,
            n,
            split: n,
            book: ShapeBook::default(),
            raw: Vec::new(),
            guesses: Vec::new(),
        }
    }

    pub fn prepare(&mut self, f: &[Site]) -> bool {
        self.n = f.len();
        self.split = f.len();
        if !self.book.build(f, self.grid) {
            return false;
        }
        let n = self.n;
        self.raw.resize(PLANES * n, 0);
        self.guesses.resize(n, Prediction::default());
        let mut next = 0u32;
        let mut lookup = Lookup::new(self.grid, f);
        let mut last = Point::default();

        for i in 0..n {
            let s = &f[i];
            let p = s.p;
            let k = kind(s, self.grid);
            let code: u32;
            if k != 4 {
                let start = (s.id >> 2).wrapping_sub(shift(k));
                if (start & (area(k) - 1)) != 0 || start >= self.grid.grid {
                    return false;
                }
                code = start.wrapping_sub(next).wrapping_mul(4).wrapping_add(k);
                next = start + area(k);
            } else {
                if self.split == n {
                    self.split = i;
                    next = 0;
                }
                let pix = s.id - 4 * self.grid.grid;
                code = pix.wrapping_sub(next);
                next = pix + 1;
            }

            self.raw[i] = code as u8;
            self.raw[n + i] = (code >> 8) as u8;
            self.raw[2 * n + i] = (code >> 16) as u8;
            self.raw[3 * n + i] = self.book.rank[k as usize][&shape(s)] as u8;
            self.raw[4 * n + i] = p.a;

            let pred = spatial_tap::<-1>(f, &last, &mut lookup, i);
            self.guesses[i] = pred;

            let z = zig(p.z.wrapping_sub(pred.z));
            self.raw[5 * n + i] = z as u8;
            self.raw[6 * n + i] = (z >> 8) as u8;
            self.raw[7 * n + i] = p.dx.wrapping_sub(pred.dx);
            self.raw[8 * n + i] = p.dy.wrapping_sub(pred.dy);
            self.raw[9 * n + i] = p.angle.wrapping_sub(pred.angle);
            self.raw[10 * n + i] = p.r.wrapping_sub(pred.r);
            self.raw[11 * n + i] = p.g.wrapping_sub(pred.g);
            self.raw[12 * n + i] = p.b.wrapping_sub(pred.b);
            last = p;
        }
        true
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Vec2 {
    pub x: i32,
    pub y: i32,
}

#[inline(always)]
pub fn match_site<'a>(lookup: &Lookup, ref_frame: &'a [Site], s: &Site, v: Vec2) -> Option<&'a Site> {
    let x = i32::from(s.p.x / 16) + v.x;
    let y = i32::from(s.p.y / 16) + v.y;
    let ink = kind(s, lookup.g) == 4;
    if ink {
        if let Some(p) = lookup.find(ref_frame, x, y, true) {
            return Some(p);
        }
    }
    lookup.find(ref_frame, x, y, false)
}

/// 16px or 32px block motion field `(vx + 128, vy + 128, mask)`.
#[derive(Clone, Debug)]
pub struct Field {
    pub span: u32,
    pub cols: u32,
    pub count: usize,
    pub data: Vec<u8>,
}

impl Field {
    pub fn new(grid: Grid, tile_side: u32) -> Self {
        let cols = grid.width.div_ceil(tile_side);
        let count = (cols * grid.height.div_ceil(tile_side)) as usize;
        Self {
            span: tile_side,
            cols,
            count,
            data: vec![0u8; 3 * count],
        }
    }

    #[inline(always)]
    pub fn tile(&self, p: &Point) -> usize {
        let sh = if self.span == 16 { 8 } else { 9 };
        (((u32::from(p.y) >> sh) * self.cols) + (u32::from(p.x) >> sh)) as usize
    }

    #[inline(always)]
    pub fn get(&self, t: usize) -> Vec2 {
        Vec2 {
            x: i32::from(self.data[t]) - 128,
            y: i32::from(self.data[t + self.count]) - 128,
        }
    }

    #[inline(always)]
    pub fn put_vector(&mut self, t: usize, v: Vec2, mask: u32) {
        self.data[t] = (128 + v.x) as u8;
        self.data[t + self.count] = (128 + v.y) as u8;
        self.data[t + self.count * 2] = mask as u8;
    }
}

#[derive(Clone, Copy, Default)]
struct VoteBucket {
    size: u32,
    id: [u32; 6],
}

/// Rare paint/angle signature displacement voting table.
pub struct Votes {
    bins: Vec<VoteBucket>,
    counts: Vec<u32>,
}

impl Votes {
    #[inline(always)]
    fn signature(p: &Point) -> usize {
        ((p.g as usize) >> 3)
            | (((p.r as usize) >> 4) << 5)
            | (((p.b as usize) >> 4) << 9)
            | (((p.angle as usize) >> 5) << 13)
    }

    pub fn new(anchor: &[Site]) -> Self {
        let mut bins = vec![VoteBucket::default(); 65536];
        for (i, s) in anchor.iter().enumerate() {
            let b = &mut bins[Self::signature(&s.p)];
            if b.size < 6 {
                b.id[b.size as usize] = i as u32;
            }
            b.size += 1;
        }
        Self {
            bins,
            counts: vec![0u32; 65536],
        }
    }

    pub fn propose<F: FnMut(i32, i32)>(
        &mut self,
        anchor: &[Site],
        current: &[Site],
        ids: &[usize],
        mut test: F,
    ) {
        let mut active = Vec::new();
        for &i in ids {
            let p = &current[i].p;
            let a = &self.bins[Self::signature(p)];
            if a.size > 6 {
                continue;
            }
            for j in 0..a.size as usize {
                let q = &anchor[a.id[j] as usize].p;
                let dx = i32::from(q.x / 16) - i32::from(p.x / 16);
                let dy = i32::from(q.y / 16) - i32::from(p.y / 16);
                if dx.abs() > 127 || dy.abs() > 127 || (dx == 0 && dy == 0) {
                    continue;
                }
                let code = ((128 + dx) + (128 + dy) * 256) as u32;
                let c = &mut self.counts[code as usize];
                if *c == 0 {
                    active.push(code);
                }
                *c += 1;
            }
        }
        let n = active.len().min(6);
        if n > 0 {
            let counts = &self.counts;
            active.sort_unstable_by(|&a, &b| {
                counts[b as usize]
                    .cmp(&counts[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            for &c in &active[..n] {
                test((c % 256) as i32 - 128, (c / 256) as i32 - 128);
            }
        }
        for c in active {
            self.counts[c as usize] = 0;
        }
    }
}

/// Block motion search and quarter-bit residual gain scorer.
pub struct Search<'a> {
    pub f: &'a [Site],
    pub ref_frame: &'a [Site],
    pub ref_lookup: &'a Lookup,
    pub l: &'a Layout,
    pub field: Field,
    pub bins: Vec<Vec<usize>>,
}

impl<'a> Search<'a> {
    pub fn new(
        current: &'a [Site],
        past_frame: &'a [Site],
        past_lookup: &'a Lookup,
        layout: &'a Layout,
        span: u32,
    ) -> Self {
        let field = Field::new(layout.grid, span);
        let mut bins = vec![Vec::new(); field.count];
        for (i, s) in current.iter().enumerate() {
            bins[field.tile(&s.p)].push(i);
        }
        Self {
            f: current,
            ref_frame: past_frame,
            ref_lookup: past_lookup,
            l: layout,
            field,
            bins,
        }
    }

    #[inline(always)]
    pub const fn cost(delta: i32) -> i32 {
        COST_LUT[(delta & 255) as usize]
    }

    pub fn motion(&self, t: usize, votes: &mut Votes) -> Vec2 {
        let mut best = u32::MAX;
        let mut v = Vec2::default();
        let points = &self.bins[t];
        let step_p = points.len().div_ceil(32);

        let test = |dx: i32, dy: i32, best: &mut u32, v: &mut Vec2| {
            if dx.abs() > 127 || dy.abs() > 127 {
                return;
            }
            let mut score = ((dx.abs() + dy.abs()) / 4) as u32;
            let mut j = 0usize;
            while j < points.len() {
                let s = &self.f[points[j]];
                let p = &s.p;
                match match_site(self.ref_lookup, self.ref_frame, s, Vec2 { x: dx, y: dy }) {
                    None => score += 120,
                    Some(q) => {
                        let r = &q.p;
                        let mut error = (i32::from(p.g) - i32::from(r.g)).unsigned_abs() * 2
                            + distance8(i32::from(p.r) - i32::from(r.r))
                            + distance8(i32::from(p.b) - i32::from(r.b));
                        if kind(s, self.l.grid) != kind(q, self.l.grid) {
                            error += 16;
                        } else {
                            error += (distance8(i32::from(p.angle) - i32::from(r.angle)) / 2)
                                .min(40)
                                + ((i32::from(p.major) - i32::from(r.major)).unsigned_abs() * 3)
                                    .min(16);
                        }
                        score += error.min(120);
                    }
                }
                if score >= *best {
                    return;
                }
                j += step_p;
            }
            *best = score;
            *v = Vec2 { x: dx, y: dy };
        };

        test(0, 0, &mut best, &mut v);
        let cols = self.field.cols as usize;
        if !t.is_multiple_of(cols) {
            let a = self.field.get(t - 1);
            if a.x != 0 || a.y != 0 {
                test(a.x, a.y, &mut best, &mut v);
            }
        }
        if t >= cols {
            let a = self.field.get(t - cols);
            if a.x != 0 || a.y != 0 {
                test(a.x, a.y, &mut best, &mut v);
            }
        }
        if best == 0 {
            return v;
        }
        votes.propose(self.ref_frame, self.f, points, |dx, dy| {
            test(dx, dy, &mut best, &mut v)
        });
        let mut step = 64i32;
        while step != 0 {
            let c = v;
            let mut x = -step;
            while x <= step {
                let mut y = -step;
                while y <= step {
                    if x != 0 || y != 0 {
                        test(c.x + x, c.y + y, &mut best, &mut v);
                    }
                    y += step;
                }
                x += step;
            }
            step /= 2;
        }
        v
    }

    pub fn gains(&self, t: usize, v: Vec2) -> (i32, u32) {
        let mut direct = 0i32;
        let mut blend = 0i32;
        let mut angle = 0i32;
        let mut normals = 0i32;

        for &i in &self.bins[t] {
            let s = &self.f[i];
            let p = &s.p;
            let pred = &self.l.guesses[i];
            let Some(r) = match_site(self.ref_lookup, self.ref_frame, s, v) else {
                continue;
            };
            let q = &r.p;
            let score = |cr: u8, cg: u8, cb: u8| {
                Self::cost(i32::from(p.r) - i32::from(cr))
                    + Self::cost(i32::from(p.g) - i32::from(cg))
                    + Self::cost(i32::from(p.b) - i32::from(cb))
            };
            let intra = score(pred.r, pred.g, pred.b);
            direct += intra - score(q.r, q.g, q.b);
            blend += intra
                - score(
                    halfway(pred.r, q.r),
                    ((i32::from(pred.g) + i32::from(q.g)) / 2) as u8,
                    halfway(pred.b, q.b),
                );
            if kind(s, self.l.grid) != 4 && kind(r, self.l.grid) == kind(s, self.l.grid) {
                angle += Self::cost(i32::from(p.angle) - i32::from(pred.angle))
                    - Self::cost(i32::from(p.angle) - i32::from(q.angle));
            }
            normals += Self::cost(i32::from(p.dx) - i32::from(pred.dx))
                + Self::cost(i32::from(p.dy) - i32::from(pred.dy))
                - Self::cost(i32::from(p.dx) - i32::from(q.dx))
                - Self::cost(i32::from(p.dy) - i32::from(q.dy));
        }

        let mut gain = 0i32;
        let mut flags = 0u32;
        let n = self.bins[t].len() as i32;
        let best_color = direct.max(blend);
        if best_color > 40 + n * 2 {
            gain += best_color - n * 2;
            flags |= if direct >= blend { 1 } else { 2 };
        }
        if angle > 38 + n / 2 {
            gain += angle - n / 2;
            flags |= CONTOUR;
        }
        if normals > 54 + n / 2 {
            gain += normals - n / 2;
            flags |= SURFACE;
        }
        (gain, flags)
    }

    pub fn solve(&mut self, search: bool) {
        let mut votes = if search {
            Some(Votes::new(self.ref_frame))
        } else {
            None
        };
        let cols = self.field.cols as usize;
        for t in 0..self.bins.len() {
            if self.bins[t].len() < 8 {
                self.field.put_vector(t, Vec2::default(), 0);
                continue;
            }
            let mut v = Vec2::default();
            let mut best = self.gains(t, v);
            if search {
                let center = self.motion(t, votes.as_mut().unwrap());
                let try_offset = |offset: Vec2, best: &mut (i32, u32), v: &mut Vec2| {
                    if offset.x.abs() > 127 || offset.y.abs() > 127 || (offset.x == 0 && offset.y == 0)
                    {
                        return;
                    }
                    let mut candidate = self.gains(t, offset);
                    candidate.0 -= 64;
                    if candidate.0 > best.0 {
                        *best = candidate;
                        *v = offset;
                    }
                };
                try_offset(center, &mut best, &mut v);
                if !t.is_multiple_of(cols) {
                    try_offset(self.field.get(t - 1), &mut best, &mut v);
                }
                if t >= cols {
                    try_offset(self.field.get(t - cols), &mut best, &mut v);
                }
                for step in [2i32, 1i32] {
                    let c = if step == 2 { center } else { v };
                    try_offset(Vec2 { x: c.x - step, y: c.y }, &mut best, &mut v);
                    try_offset(Vec2 { x: c.x + step, y: c.y }, &mut best, &mut v);
                    try_offset(Vec2 { x: c.x, y: c.y - step }, &mut best, &mut v);
                    try_offset(Vec2 { x: c.x, y: c.y + step }, &mut best, &mut v);
                }
            }
            self.field.put_vector(t, v, best.1);
        }
    }
}

#[inline(always)]
pub fn compensate(
    g: Grid,
    s: &Site,
    mut pred: Prediction,
    past_frame: &[Site],
    past_lookup: &Lookup,
    field: &Field,
) -> Prediction {
    let t = field.tile(&s.p);
    let mask = u32::from(field.data[t + 2 * field.count]);
    if mask == 0 {
        return pred;
    }
    let Some(r) = match_site(past_lookup, past_frame, s, field.get(t)) else {
        return pred;
    };
    let q = &r.p;
    if (mask & 1) != 0 {
        pred.r = q.r;
        pred.g = q.g;
        pred.b = q.b;
    } else if (mask & 2) != 0 {
        pred.r = halfway(pred.r, q.r);
        pred.g = ((i32::from(pred.g) + i32::from(q.g)) / 2) as u8;
        pred.b = halfway(pred.b, q.b);
    }
    if (mask & CONTOUR) != 0 && kind(s, g) != 4 && kind(s, g) == kind(r, g) {
        pred.angle = q.angle;
    }
    if (mask & SURFACE) != 0 {
        pred.dx = q.dx;
        pred.dy = q.dy;
    }
    pred
}

pub fn residuals(
    f: &[Site],
    l: &Layout,
    past_frame: &[Site],
    past_lookup: &Lookup,
    field: &Field,
) -> Vec<u8> {
    let mut result = l.raw.clone();
    let n = l.n;
    for (i, s) in f.iter().enumerate() {
        let p = &s.p;
        let pred = compensate(l.grid, s, l.guesses[i], past_frame, past_lookup, field);
        result[7 * n + i] = p.dx.wrapping_sub(pred.dx);
        result[8 * n + i] = p.dy.wrapping_sub(pred.dy);
        result[9 * n + i] = p.angle.wrapping_sub(pred.angle);
        result[10 * n + i] = p.r.wrapping_sub(pred.r);
        result[11 * n + i] = p.g.wrapping_sub(pred.g);
        result[12 * n + i] = p.b.wrapping_sub(pred.b);
    }
    result
}

pub fn packet<E: FrameEncoder>(
    l: &Layout,
    residual: &[u8],
    vectors: &[u8],
    patches: &[u8],
    z: &mut E,
    level: i32,
) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    put_u32(&mut buf, l.split as u32);
    let mut color = Vec::new();
    let rgb = &residual[10 * l.n..13 * l.n];
    if l.n >= 8192 && level >= 6 {
        color = rans::paint::encode(rgb, l.n);
        let standard = z.price(rgb, 6)?;
        if z.price(&color, 6)? + 64 >= standard {
            color.clear();
        }
    }
    put_u32(&mut buf, color.len() as u32);
    for table in &l.book.table {
        put_u32(&mut buf, table.len() as u32);
        for &v in table {
            put_u32(&mut buf, v);
        }
    }
    buf.extend_from_slice(vectors);
    if color.is_empty() {
        buf.extend_from_slice(residual);
    } else {
        buf.extend_from_slice(&residual[..10 * l.n]);
    }
    buf.extend_from_slice(&color);
    buf.extend_from_slice(patches);
    z.compress(&buf, level)
}

pub fn delta<E: FrameEncoder>(
    o: &Options,
    l: &Layout,
    f: &[Site],
    previous: &[Site],
    patches: &[u8],
    z: &mut E,
) -> Result<Vec<u8>> {
    let mut lookup = Lookup::new(l.grid, previous);
    for i in 0..previous.len() {
        lookup.add(previous, i);
    }
    let mut search = Search::new(f, previous, &lookup, l, SIDE);
    let mut trial = |move_search: bool| -> Result<Vec<u8>> {
        search.solve(move_search);
        let data = residuals(f, l, previous, &lookup, &search.field);
        packet(l, &data, &search.field.data, patches, z, o.level)
    };
    let mut best = trial(o.motion)?;
    if o.plan && o.motion {
        let stationary = trial(false)?;
        if stationary.len() < best.len() {
            best = stationary;
        }
    }
    Ok(best)
}

/// DP keyframe group planner (16-frame / 48 MiB bounded window).
#[derive(Default)]
pub struct Planner {
    groups: Vec<PlanGroup>,
    first: u32,
    best: usize,
    bytes: usize,
}

struct PlanGroup {
    anchor: Frame,
    packets: Vec<Vec<u8>>,
    cost: u64,
    parent: usize,
}

impl Planner {
    pub fn full(&self) -> bool {
        self.groups.len() >= 16 || self.bytes >= (48usize << 20)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append<E: FrameEncoder>(
        &mut self,
        o: &Options,
        z: &mut E,
        index: u32,
        key: Vec<u8>,
        f: Frame,
        l: &Layout,
        patches: &[u8],
    ) -> Result<()> {
        let here = self.groups.len();
        let mut current = PlanGroup {
            anchor: Frame::new(),
            packets: Vec::new(),
            cost: 0,
            parent: 0,
        };
        if here == 0 {
            self.first = index;
        } else {
            current.parent = self.best;
            current.cost = self.groups[self.best].cost;
        }
        self.bytes += key.len();
        current.cost += key.len() as u64;
        current.packets.push(key);
        self.best = here;
        let mut price = current.cost;

        if here >= o.group as usize {
            self.groups[here - o.group as usize].anchor = Frame::new();
        }
        let max_back = (o.group as usize).min(here + 1);
        for back in 1..max_back {
            let g = &mut self.groups[here - back];
            let d = delta(o, l, &f, &g.anchor, patches, z)?;
            self.bytes += d.len();
            g.cost += d.len() as u64;
            g.packets.push(d);
            if g.cost < price {
                self.best = here - back;
                price = g.cost;
            }
        }
        current.anchor = f;
        self.groups.push(current);
        Ok(())
    }

    pub fn flush<F>(&mut self, mut emit: F) -> Result<()>
    where
        F: FnMut(u32, u32, &[u8]) -> Result<()>,
    {
        if self.groups.is_empty() {
            return Ok(());
        }
        let mut path = vec![0usize; self.groups.len()];
        let mut end = self.groups.len();
        let mut idx = self.best;
        while end > 0 {
            path[idx..end].fill(idx);
            end = idx;
            idx = self.groups[idx].parent;
        }
        for (i, &id) in path.iter().enumerate() {
            emit(
                self.first + i as u32,
                self.first + id as u32,
                &self.groups[id].packets[i - id],
            )?;
        }
        self.groups.clear();
        self.bytes = 0;
        Ok(())
    }
}

/// Reusable decoder scratch space for lattice packets.
#[derive(Default)]
pub struct Workspace {
    pub residual: Vec<u8>,
    pub nodes: Vec<u8>,
    pub key_nodes: Vec<u8>,
    pub models: Vec<u32>,
    pub depth: Vec<u32>,
    pub working: Option<Box<Lookup>>,
}

/// Decoded plane views returned by [`read_planes`].
pub struct Residuals {
    pub field: Field,
    pub shapes: [Vec<u32>; 5],
    pub has_direct: bool,
    pub lanes_in_work: bool,
    pub lanes_offset: usize,
    pub rgb_in_work: bool,
    pub rgb_offset: usize,
    pub split: usize,
    pub end: usize,
}

impl Residuals {
    #[inline(always)]
    pub fn lanes<'a>(&self, data: &'a [u8], work: &'a Workspace) -> &'a [u8] {
        if self.lanes_in_work {
            &work.residual[self.lanes_offset..]
        } else {
            &data[self.lanes_offset..]
        }
    }

    #[inline(always)]
    pub fn rgb<'a>(&self, data: &'a [u8], work: &'a Workspace) -> &'a [u8] {
        if self.rgb_in_work {
            &work.residual[self.rgb_offset..]
        } else {
            &data[self.rgb_offset..]
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn read_planes(
    data: &[u8],
    n: usize,
    g: Grid,
    past_frame: Option<&[Site]>,
    key: bool,
    flags: u32,
    cached_tree: &mut Option<Box<forest::Map>>,
    work: &mut Workspace,
    keep_tree: bool,
    mut dest: Option<&mut [u32]>,
) -> Result<Residuals> {
    let mut pos = 0usize;
    let take = |pos: &mut usize| -> Result<u32> {
        check(*pos + 4 <= data.len(), "Truncated lattice header")?;
        let v = read_u32(data, *pos);
        *pos += 4;
        Ok(v)
    };

    let split = take(&mut pos)? as usize;
    let color_bytes = take(&mut pos)? as usize;
    let packed = (flags & 1) != 0;
    if packed {
        let min_ctx = if (flags & 16) != 0 {
            rans::context::EXPANDED
        } else {
            rans::context::MINIMUM
        };
        let max_ctx = n
            .checked_mul(16)
            .and_then(|v| min_ctx.checked_add(v))
            .ok_or(crate::Error::Invalid("Invalid lattice planes"))?;
        check(color_bytes >= min_ctx && color_bytes <= max_ctx, "Bad context length")?;
    } else {
        let max_paint = n
            .checked_mul(6)
            .and_then(|v| rans::paint::HEADER_BYTES.checked_add(v))
            .ok_or(crate::Error::Invalid("Oversized paint section"))?;
        check(
            color_bytes == 0 || color_bytes <= max_paint,
            "Oversized paint section",
        )?;
    }
    check(split <= n, "Invalid refinement offset")?;

    let mut shapes: [Vec<u32>; 5] = Default::default();
    for (k, table) in shapes.iter_mut().enumerate() {
        let length = take(&mut pos)? as usize;
        check(length <= 256, "Invalid shape table length")?;
        table.resize(length, 0);
        for value in table.iter_mut() {
            let v = take(&mut pos)?;
            check(
                (v & 255) < 8 && (((v >> 8) & 255) == 12) == (k == 4),
                "Invalid lattice shape",
            )?;
            *value = v;
        }
    }

    let mut field = Field::new(g, if (flags & 2) != 0 { 16 } else { SIDE });
    if !key {
        let flen = field.data.len();
        check(pos + flen <= data.len(), "Truncated motion field")?;
        field.data.copy_from_slice(&data[pos..pos + flen]);
        pos += flen;
        for i in 0..field.count {
            let mask = field.data[2 * field.count + i];
            check(mask < 16 && (mask & 3) != 3, "Invalid motion mode")?;
        }
    }

    let is_tree = (flags & 4) != 0;
    let tree_size = if is_tree { take(&mut pos)? as usize } else { 0 };
    let branch_start = pos;
    if is_tree {
        check(
            tree_size >= 4 && tree_size <= 3 * n && tree_size <= data.len() - pos,
            "Tree length",
        )?;
        pos += tree_size;
    }

    let plane_count = if is_tree {
        2usize
    } else if packed {
        5usize
    } else {
        10usize
    };
    let color_section = if color_bytes != 0 {
        color_bytes
    } else {
        n.checked_mul(3)
            .ok_or(crate::Error::Invalid("Invalid lattice planes"))?
    };
    let plane_bytes = plane_count
        .checked_mul(n)
        .ok_or(crate::Error::Invalid("Invalid lattice planes"))?;
    let end = pos
        .checked_add(plane_bytes)
        .and_then(|v| v.checked_add(color_section))
        .ok_or(crate::Error::Invalid("Invalid lattice planes"))?;
    let max_patches = n
        .checked_mul(2)
        .ok_or(crate::Error::Invalid("Invalid lattice planes"))?;
    check(
        end <= data.len()
            && data.len() - end <= max_patches
            && (data.len() - end).is_multiple_of(8),
        "Invalid lattice planes",
    )?;

    let planes_start = pos;
    let (lanes_in_work, lanes_offset, rgb_in_work, rgb_offset);

    if packed {
        check(color_bytes > 0, "Missing model data")?;
        work.residual.resize(PLANES * n, 0);
        if is_tree {
            if (flags & 8) != 0 && cached_tree.is_none() {
                let pf = past_frame.ok_or(crate::Error::Invalid("Missing key tree"))?;
                let mut boundary = 0usize;
                while boundary < pf.len() && kind(&pf[boundary], g) < 4 {
                    boundary += 1;
                }
                let storage = core::mem::take(&mut work.key_nodes);
                let mut m = Box::new(forest::Map::new(g, storage));
                check(m.build(pf, boundary), "Overlapping key tree")?;
                m.mark(pf, boundary);
                *cached_tree = Some(m);
            }
            let storage = core::mem::take(&mut work.nodes);
            let past_map = if (flags & 8) != 0 {
                cached_tree.as_deref()
            } else {
                None
            };
            let mut walker = forest::Walker::new(
                g,
                &field,
                past_map,
                None,
                Some(&mut work.residual),
                n,
                split,
                storage,
            );
            walker.direct = dest.take();
            let branch = &data[branch_start..branch_start + tree_size];
            if (flags & 32) != 0 {
                walker.decode_batch(branch)?;
            } else {
                walker.decode_range(branch)?;
            }
            if keep_tree && key {
                *cached_tree = Some(Box::new(walker.map));
            } else {
                work.nodes = walker.map.tree;
            }
        }
        let mut raw_idx = 0usize;
        for &k in &rans::context::RAW_LANES {
            if is_tree && k < 3 {
                continue;
            }
            let src_off = planes_start + raw_idx * n;
            work.residual[k * n..(k + 1) * n].copy_from_slice(&data[src_off..src_off + n]);
            raw_idx += 1;
        }
        let ctx_src = &data[planes_start + raw_idx * n..planes_start + raw_idx * n + color_bytes];
        if (flags & 16) != 0 {
            rans::context::decode::<true>(ctx_src, &mut work.residual, n, split, Some(&mut work.models))?;
        } else {
            rans::context::decode::<false>(ctx_src, &mut work.residual, n, split, Some(&mut work.models))?;
        }
        lanes_in_work = true;
        lanes_offset = 0;
        rgb_in_work = true;
        rgb_offset = 10 * n;
    } else if color_bytes != 0 {
        let paint_src = &data[planes_start + 10 * n..planes_start + 10 * n + color_bytes];
        work.residual.resize(3 * n, 0);
        rans::paint::decode(paint_src, &mut work.residual, n)?;
        lanes_in_work = false;
        lanes_offset = planes_start;
        rgb_in_work = true;
        rgb_offset = 0;
    } else {
        lanes_in_work = false;
        lanes_offset = planes_start;
        rgb_in_work = false;
        rgb_offset = planes_start + 10 * n;
    }

    Ok(Residuals {
        field,
        shapes,
        has_direct: is_tree,
        lanes_in_work,
        lanes_offset,
        rgb_in_work,
        rgb_offset,
        split,
        end,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn unpack(
    data: &[u8],
    n: usize,
    g: Grid,
    anchor_sites: &[Site],
    previous: &mut Option<Box<Lookup>>,
    key: bool,
    pose: &mut Pose,
    flags: u32,
    cached_tree: &mut Option<Box<forest::Map>>,
    work: &mut Workspace,
    capture_inspect: bool,
) -> Result<()> {
    check(key || previous.is_some(), "Missing reference")?;
    let past_frame = if key { None } else { Some(anchor_sites) };
    let inputs = read_planes(
        data,
        n,
        g,
        past_frame,
        key,
        flags,
        cached_tree,
        work,
        false,
        None,
    )?;

    let planes_start = if inputs.lanes_in_work {
        &work.residual[inputs.lanes_offset..]
    } else {
        &data[inputs.lanes_offset..]
    };
    let split = inputs.split;
    let end = inputs.end;

    pose.sites.resize(n, Site::default());
    let mut next = 0u32;
    for i in 0..n {
        let code = u32::from(planes_start[i])
            | (u32::from(planes_start[n + i]) << 8)
            | (u32::from(planes_start[2 * n + i]) << 16);
        let k: u32;
        let id: u32;
        if i < split {
            k = code & 3;
            let start = next.wrapping_add(code >> 2) & 0x3fffff;
            check(start < g.grid && (start & (area(k) - 1)) == 0, "Invalid leaf")?;
            id = 4 * (start + shift(k)) + k;
            next = start + area(k);
        } else {
            if i == split {
                next = 0;
            }
            k = 4;
            let pix = next.wrapping_add(code) & 0xffffff;
            check(pix < g.grid, "Invalid refinement")?;
            id = 4 * g.grid + pix;
            next = pix + 1;
        }
        check(i == 0 || id >= pose.sites[i - 1].id, "Unsorted lattice")?;
        let mut p = Point::default();
        g.center(id, &mut p);
        let index = planes_start[3 * n + i] as usize;
        check(index < inputs.shapes[k as usize].len(), "Invalid shape index")?;
        let sh = inputs.shapes[k as usize][index];
        p.major = (sh >> 8) as u8;
        p.minor = (sh >> 16) as u8;
        p.thickness = (sh >> 24) as u8;
        p.a = planes_start[4 * n + i];
        pose.sites[i] = Site {
            id,
            p,
            group: sh as u8,
        };
    }

    if capture_inspect {
        pose.unsorted_guide.resize(4 * n, 0);
    } else {
        pose.unsorted_guide.clear();
    }

    let mut last = Point::default();

    #[allow(clippy::too_many_arguments)]
    fn recover<const LAYER: i32, const DELTA: bool>(
        g: Grid,
        sites: &mut [Site],
        lookup: &mut Lookup,
        past_frame: &[Site],
        past_lookup: Option<&Lookup>,
        field: &Field,
        planes_start: &[u8],
        rgb: &[u8],
        n: usize,
        start: usize,
        stop: usize,
        last: &mut Point,
        guide: &mut [u8],
    ) {
        let capture = !guide.is_empty();
        for i in start..stop {
            let mut pred = spatial_tap::<LAYER>(sites, last, lookup, i);
            if DELTA {
                let pl = past_lookup.unwrap();
                pred = compensate(g, &sites[i], pred, past_frame, pl, field);
            }
            if capture {
                let gslot = &mut guide[4 * i..4 * i + 4];
                gslot[0] = pred.r.wrapping_add(pred.g);
                gslot[1] = pred.g;
                gslot[2] = pred.b.wrapping_add(pred.g);
                gslot[3] = 0;
                if DELTA {
                    let pl = past_lookup.unwrap();
                    let t = field.tile(&sites[i].p);
                    let mode = field.data[t + 2 * field.count] & 3;
                    if mode != 0 && match_site(pl, past_frame, &sites[i], field.get(t)).is_some() {
                        gslot[3] = mode;
                    }
                }
            }
            let p = &mut sites[i].p;
            let dz = u16::from(planes_start[5 * n + i]) | (u16::from(planes_start[6 * n + i]) << 8);
            p.z = pred.z.wrapping_add(unzig(dz));
            p.dx = pred.dx.wrapping_add(planes_start[7 * n + i]);
            p.dy = pred.dy.wrapping_add(planes_start[8 * n + i]);
            p.angle = pred.angle.wrapping_add(planes_start[9 * n + i]);
            p.r = pred.r.wrapping_add(rgb[i]);
            p.g = pred.g.wrapping_add(rgb[n + i]);
            p.b = pred.b.wrapping_add(rgb[2 * n + i]);
            *last = *p;
        }
    }

    if !key {
        let mut working = match work.working.take() {
            Some(mut l) => {
                l.reset(&pose.sites);
                l
            }
            None => Box::new(Lookup::new(g, &pose.sites)),
        };
        let planes_start = if inputs.lanes_in_work {
            &work.residual[inputs.lanes_offset..]
        } else {
            &data[inputs.lanes_offset..]
        };
        let rgb = if inputs.rgb_in_work {
            &work.residual[inputs.rgb_offset..]
        } else {
            &data[inputs.rgb_offset..]
        };
        let past_lookup_ref = previous.as_deref();
        recover::<0, true>(
            g,
            &mut pose.sites,
            &mut working,
            anchor_sites,
            past_lookup_ref,
            &inputs.field,
            planes_start,
            rgb,
            n,
            0,
            split,
            &mut last,
            &mut pose.unsorted_guide,
        );
        recover::<1, true>(
            g,
            &mut pose.sites,
            &mut working,
            anchor_sites,
            past_lookup_ref,
            &inputs.field,
            planes_start,
            rgb,
            n,
            split,
            n,
            &mut last,
            &mut pose.unsorted_guide,
        );
        work.working = Some(working);
    } else {
        let lookup: &mut Lookup = match previous {
            Some(l) => {
                l.reset(&pose.sites);
                l.as_mut()
            }
            None => {
                *previous = Some(Box::new(Lookup::new(g, &pose.sites)));
                previous.as_mut().unwrap().as_mut()
            }
        };
        let planes_start = if inputs.lanes_in_work {
            &work.residual[inputs.lanes_offset..]
        } else {
            &data[inputs.lanes_offset..]
        };
        let rgb = if inputs.rgb_in_work {
            &work.residual[inputs.rgb_offset..]
        } else {
            &data[inputs.rgb_offset..]
        };
        recover::<0, false>(
            g,
            &mut pose.sites,
            lookup,
            anchor_sites,
            None,
            &inputs.field,
            planes_start,
            rgb,
            n,
            0,
            split,
            &mut last,
            &mut pose.unsorted_guide,
        );
        recover::<1, false>(
            g,
            &mut pose.sites,
            lookup,
            anchor_sites,
            None,
            &inputs.field,
            planes_start,
            rgb,
            n,
            split,
            n,
            &mut last,
            &mut pose.unsorted_guide,
        );
    }

    scatter(pose, data, end, data.len(), Some(&mut work.depth))
}
