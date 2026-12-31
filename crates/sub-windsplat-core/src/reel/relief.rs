//! The relief packet stores a disjoint covering and its surface attributes.
//! The eligibility test is exact. Records outside this grammar use ordered
//! bytes, including arbitrary tie order, overlaps and noncanonical contours.
use super::entropy;
use crate::error::{check, Error, Result};
use crate::wire::{put_u32, read_u32};
use crate::{FrameDecoder, FrameEncoder, Options, Point, ZstdCodec};
use alloc::{vec, vec::Vec};

const BAD: Error = Error::Invalid("Invalid SplatReel surface");
const SHORT: usize = 8192;
const EXTENDED: u8 = 0x80;
const SIDE: [usize; 4] = [1, 2, 4, 8];
const SPREAD: [usize; 8] = [0, 1, 4, 5, 16, 17, 20, 21];

#[inline]
fn level(p: Point) -> usize {
    // Aligned centers have three zero low bits. A sentinel caps the
    // trailing-zero count at the largest footprint level.
    ((p.x >> 3) | 8).trailing_zeros() as usize
}

// Auxiliary samples use a learned occupancy map over parent opacities
// when that relation is exact; otherwise send the actual presence bits.
// A tiny color lift is selected from data. Everything else is a residual.
fn ink_predict(p: Point, gain: u8) -> [u8; 12] {
    let mul = |x: u8| (u16::from(x) * u16::from(gain) / 2) as u8;
    let [lo, hi] = p.z.to_le_bytes();
    [
        lo,
        hi,
        p.dx,
        p.dy,
        0,
        0,
        0,
        0,
        mul(p.r),
        mul(p.g),
        mul(p.b),
        0,
    ]
}

fn put_ink(points: &[Point], layers: &[Option<Point>], meta: &mut Vec<u8>) {
    let mut opacity = [0u8; 32];
    let mut cost = [0u64; 3];
    for (&q, &p) in points.iter().zip(layers) {
        if let Some(p) = p {
            opacity[q.a as usize / 8] |= 1 << (q.a & 7);
            for (gain, sum) in cost.iter_mut().enumerate() {
                let pred = ink_predict(q, gain as u8);
                *sum += u64::from(pred[8].abs_diff(p.r))
                    + u64::from(pred[9].abs_diff(p.g))
                    + u64::from(pred[10].abs_diff(p.b));
            }
        }
    }
    let exact = points.iter().zip(layers).all(|(q, p)| {
        p.is_some() == (q.x & 8 != 0 && opacity[q.a as usize / 8] >> (q.a & 7) & 1 != 0)
    });
    let gain = (0..3).min_by_key(|&i| cost[i]).unwrap() as u8;
    meta.push(gain + if exact { 0 } else { 4 });
    if exact {
        meta.extend_from_slice(&opacity)
    } else {
        for chunk in layers.chunks(8) {
            meta.push(
                chunk
                    .iter()
                    .enumerate()
                    .fold(0, |mask, (j, p)| mask | (u8::from(p.is_some()) << j)),
            )
        }
    }
    for (&q, &p) in points.iter().zip(layers) {
        if let Some(p) = p {
            let mut raw = [0; 16];
            p.write_le_bytes(&mut raw);
            for (&x, pred) in raw[4..].iter().zip(ink_predict(q, gain)) {
                meta.push(x.wrapping_sub(pred))
            }
        }
    }
}

fn get_ink(points: &[Point], meta: &[u8], count: usize) -> Result<Vec<Point>> {
    let (&kind, rest) = meta.split_first().ok_or(BAD)?;
    let by_index = kind & 4 != 0;
    check(kind < 7 && kind & 3 <= 2, "SplatReel layer prediction")?;
    let (map, mut edits) = rest
        .split_at_checked(if by_index {
            points.len().div_ceil(8)
        } else {
            32
        })
        .ok_or(BAD)?;
    check(edits.len() == 12 * count, "SplatReel layer length")?;
    let mut ink = Vec::with_capacity(count);
    for (i, &q) in points.iter().enumerate() {
        let idx = if by_index { i } else { q.a as usize };
        if map[idx / 8] >> (idx & 7) & 1 == 0 || (!by_index && q.x & 8 == 0) {
            continue;
        }
        let (res, rest) = edits.split_first_chunk::<12>().ok_or(BAD)?;
        edits = rest;
        let mut raw = [0; 16];
        raw[..2].copy_from_slice(&q.x.to_le_bytes());
        raw[2..4].copy_from_slice(&q.y.to_le_bytes());
        for (j, pred) in ink_predict(q, kind & 3).into_iter().enumerate() {
            raw[4 + j] = res[j].wrapping_add(pred)
        }
        ink.push(Point::from_le_bytes(&raw));
    }
    check(edits.is_empty(), "SplatReel layer coverage")?;
    Ok(ink)
}

#[derive(Default)]
struct Tile {
    root: u8,
    quads: [u8; 16],
    slot: usize,
    cover: u64,
    starts: u64,
}

// At most 17 configurations of a disjoint 2x2 cell: a single large
// footprint or one of the sixteen subsets of its four children.
fn arrange(src: &[u8], o: &Options, meta: &mut Vec<u8>) -> Option<(Vec<Point>, bool)> {
    let width = o.width.div_ceil(8) as usize;
    let height = o.height.div_ceil(8) as usize;
    let mut tiles: Vec<Tile> = (0..width * height).map(|_| Tile::default()).collect();
    let mut slots = vec![[0u32; 64]];
    let mut shapes = [None; 4];
    let mut varying = false;
    let mut layers: Vec<Option<Point>> = Vec::new();
    let mut actual = 0;

    let mut prev = (0, 0);
    for (i, r) in src.chunks_exact(16).enumerate() {
        let p = Point::from_le_bytes(r.try_into().unwrap());
        let (x, y) = (p.x as usize, p.y as usize);
        if x >= width * 128 || y >= height * 128 || x & 7 != 0 {
            return None;
        }
        let edge = p.major == 12;
        let k = if edge { 0 } else { level(p) };
        let size = SIDE[k];
        let mask = size * 16 - 1;
        if x & mask != 8 * size || y & mask != 8 * size {
            return None;
        }
        let t = (y >> 7) * width + (x >> 7);
        let m = SPREAD[((x - 8 * size) >> 4) & 7] + 2 * SPREAD[((y - 8 * size) >> 4) & 7];
        let id = if edge {
            (1 << 28) + (y << 12) + (x >> 4)
        } else {
            t * 64 + m
        };
        let key = (!p.z, id);
        if i > 0 && key <= prev {
            return None;
        }
        prev = key;
        let tile = &mut tiles[t];
        if edge {
            if tile.slot == 0 {
                return None;
            }
            if layers.is_empty() {
                layers.resize(src.len() / 16, None);
            }
            let j = slots[tile.slot][m] as usize;
            if j == 0 || layers[j - 1].is_some() {
                return None;
            }
            let parent = Point::from_le_bytes(src[(j - 1) * 16..j * 16].try_into().unwrap());
            if (p.x, p.y) != (parent.x, parent.y) {
                return None;
            }
            layers[j - 1] = Some(p);
            actual += 1;
            continue;
        }

        let shape = [p.major, p.minor, p.thickness, p.angle];
        let pal = shapes[k].get_or_insert(shape);
        if pal[..3] != shape[..3] {
            return None;
        }
        varying |= pal[3] != shape[3];
        let footprint = (u64::MAX >> (64 - size * size)) << m;
        if tile.cover & footprint != 0 {
            return None;
        }
        tile.cover |= footprint;
        tile.starts |= 1u64 << m;
        if tile.slot == 0 {
            tile.slot = slots.len();
            slots.push([0; 64]);
        }
        slots[tile.slot][m] = (i + 1) as u32;
        match k {
            3 => tile.root = 255,
            2 => tile.root |= 1 << ((m / 16) * 2),
            _ => {
                tile.root |= 2 << ((m / 16) * 2);
                tile.quads[m / 4] |= if k == 1 { 16 } else { 1 << (m & 3) };
            }
        }
    }

    let mut overlay = Vec::new();
    let n = src.len() / 16 - actual;
    let mut points = Vec::with_capacity(n);
    meta.push(u8::from(actual != 0) + 2 * u8::from(varying));
    put_u32(meta, n as u32);
    for s in shapes {
        meta.extend_from_slice(&s.unwrap_or_default())
    }
    for tile in tiles {
        meta.push(tile.root);
        if tile.root == 0 {
            continue;
        }
        if tile.root != 255 {
            for g in 0..4 {
                if (tile.root >> (2 * g)) & 3 == 2 {
                    meta.extend_from_slice(&tile.quads[4 * g..4 * g + 4]);
                }
            }
        }
        // Enumerate occupied Morton origins, not all 64 possible slots.
        let mut starts = tile.starts;
        let indices = &slots[tile.slot];
        while starts != 0 {
            let j = indices[starts.trailing_zeros() as usize] as usize - 1;
            starts &= starts - 1;
            if actual != 0 {
                overlay.push(layers[j])
            }
            points.push(Point::from_le_bytes(
                src[16 * j..16 * j + 16].try_into().unwrap(),
            ));
        }
    }
    if actual != 0 {
        put_ink(&points, &overlay, meta)
    }
    Some((points, varying))
}

fn expand(meta: &mut &[u8], o: &Options, n: usize, points: &mut Vec<Point>) -> Result<()> {
    points.clear();
    points.reserve(n);
    let width = o.width.div_ceil(8);
    let height = o.height.div_ceil(8);
    let shapes = &meta[5..21];
    // Build local prototypes once. Each leaf needs just a tile translation
    // instead of a Morton deinterleave and a shape lookup per point.
    let mut proto = [[Point::default(); 64]; 4];
    for (k, row) in proto.iter_mut().enumerate() {
        let s = &shapes[4 * k..];
        let ext = 8u16 << k;
        let coord = |v: usize| ((v & 1) + ((v >> 1) & 2) + ((v >> 2) & 4)) as u16 * 16 + ext;
        for (m, p) in row.iter_mut().enumerate().step_by(1 << (2 * k)) {
            *p = Point {
                x: coord(m),
                y: coord(m >> 1),
                major: s[0],
                minor: s[1],
                angle: s[3],
                thickness: s[2],
                ..Default::default()
            };
        }
    }
    let mut rest = &meta[21..];
    for y in 0..height {
        for x in 0..width {
            let (&tag, r) = rest.split_first().ok_or(BAD)?;
            rest = r;
            if tag == 0 {
                continue;
            }
            let mut push = |m: usize, k: usize| {
                let mut p = proto[k][m];
                p.x += x as u16 * 128;
                p.y += y as u16 * 128;
                points.push(p);
            };
            if tag == 255 {
                push(0, 3)
            } else {
                for g in 0..4 {
                    match (tag >> (2 * g)) & 3 {
                        0 => (),
                        1 => push(16 * g, 2),
                        2 => {
                            let (quads, r) = rest.split_first_chunk::<4>().ok_or(BAD)?;
                            rest = r;
                            for (q, &v) in quads.iter().enumerate() {
                                let m = 16 * g + 4 * q;
                                if v == 16 {
                                    push(m, 1)
                                } else if v == 15 {
                                    push(m, 0);
                                    push(m + 1, 0);
                                    push(m + 2, 0);
                                    push(m + 3, 0);
                                } else if v < 16 {
                                    let mut bits = v;
                                    while bits != 0 {
                                        push(m + bits.trailing_zeros() as usize, 0);
                                        bits &= bits - 1
                                    }
                                } else {
                                    return Err(BAD);
                                }
                            }
                        }
                        _ => return Err(BAD),
                    }
                }
            }
            check(points.len() <= n, "SplatReel surface overrun")?;
        }
    }
    check(points.len() == n, "SplatReel surface count")?;
    *meta = rest;
    Ok(())
}

// Use a frontier instead of a full-resolution reference image. In Z order,
// a leaf's complete top and left borders have already been visited. Each
// pixel column/row remembers the last leaf covering it, even across tiles.
type Planes = [Vec<u8>; 9];

fn prepare_planes(planes: &mut Planes, n: usize, dense: bool) {
    // The extended paint layout only touches RGBA residuals.
    let range = if dense { 3..7 } else { 0..planes.len() };
    for plane in &mut planes[range] {
        plane.resize(n, 0);
    }
}

#[inline]
fn step<const DEC: bool>(x: &mut u8, d: &mut u8, p: u8) {
    if DEC {
        *x = d.wrapping_add(p)
    } else {
        *d = x.wrapping_sub(p)
    }
}
#[inline]
fn avg(a: u8, b: u8) -> u8 {
    ((u16::from(a) + u16::from(b) + 1) >> 1) as u8
}

#[inline]
fn depth_gain(points: &[Point]) -> u8 {
    // Least squares on same-row, unit-spaced pairs. The factor of eight
    // converts from per-pixel derivatives to a Q7 gain per Q12.4 unit.
    let mut cross = 0i64;
    let mut energy = 0i64;
    for w in points.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a.y == b.y && u32::from(a.x) + 16 == u32::from(b.x) {
            let dx = i64::from(a.dx) - 128;
            cross += dx * (i64::from(a.z) - i64::from(b.z));
            energy += dx * dx;
        }
    }
    ((8 * cross + energy / 2) / energy.max(1)).clamp(0, 127) as u8
}

#[inline]
fn depth<const FORWARD: bool>(a: Point, p: Point, gain: i32) -> i32 {
    let (dx, dy) = (
        i32::from(p.x) - i32::from(a.x),
        i32::from(p.y) - i32::from(a.y),
    );
    let gx = i32::from(a.dx) - 128;
    let gy = i32::from(a.dy) - 128;
    let diff = if FORWARD {
        -((gain * (dx * gx + dy * gy) + 64) >> 7)
    } else {
        (dx * (gx + i32::from(p.dx) - 128) + dy * (gy + i32::from(p.dy) - 128) + 16) >> 5
    };
    i32::from(a.z) + diff
}

// A planar region, UI panel or backdrop often has a field of the form
// max(f(x),g(y)): each axis places a lower bound on depth. Marginal
// minima recover the two envelopes at most sites. Transmit the envelopes
// and XOR the full stored tuple, so occlusion and curved seams are exact.
fn geometry(p: Point) -> u32 {
    u32::from(p.z) << 16 | u32::from(p.dx) << 8 | u32::from(p.dy)
}
fn assign(p: &mut Point, v: u32) {
    p.z = (v >> 16) as u16;
    p.dx = (v >> 8) as u8;
    p.dy = v as u8;
}
fn axis_len(o: &Options) -> usize {
    ((o.width.div_ceil(8) + o.height.div_ceil(8)) * 16) as usize
}
fn axis_cols(o: &Options) -> usize {
    o.width.div_ceil(8) as usize * 16
}

// Learn one optional screen-space depth field for the clip, independently
// of record index and painter order. Fine centers and integer centers are
// disjoint parity classes. The field is part of the checksummed directory.
fn map_len(o: &Options) -> usize {
    axis_cols(o) * (axis_len(o) - axis_cols(o)) / 2
}
#[inline]
fn key(x: u16, y: u16, o: &Options) -> usize {
    let width = o.width.div_ceil(8) as usize * 8;
    let layer = if x & 8 == 0 {
        o.height.div_ceil(8) as usize * 8
    } else {
        0
    };
    (layer + usize::from(y >> 4)) * width + usize::from(x >> 4)
}

pub(super) fn read_prior(o: &Options, z: &mut ZstdCodec, bytes: &[u8]) -> Result<Vec<[u8; 4]>> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    let n = map_len(o);
    check(
        o.stride == 16 && n <= 8 * 1024 * 1024,
        "SplatReel field size",
    )?;
    // Keep the field in wire order. Both codecs can use the same storage
    // without allocating and converting a second, up to 32 MiB, copy.
    let mut map = vec![[0; 4]; n];
    z.decompress_exact(bytes, map.as_flattened_mut())?;
    Ok(map)
}

pub(super) fn learn(
    o: &Options,
    drawings: &[crate::Drawing],
    z: &mut ZstdCodec,
    data: &mut Vec<u8>,
) -> Result<Vec<[u8; 4]>> {
    let n = map_len(o);
    if o.stride != 16 || drawings.len() < 3 || n > 8 * 1024 * 1024 {
        return Ok(Vec::new());
    }
    let mut freq = 0i64;
    let mut records = 0u64;
    let mut majority = 0;
    // Estimate a useful background value without a dense histogram.
    for d in drawings {
        records += d.records.len() as u64 / 16;
        for r in d.records.chunks_exact(16).step_by(16) {
            let v = geometry(Point::from_le_bytes(r.try_into().unwrap()));
            if freq == 0 {
                majority = v
            }
            freq += if majority == v { 1 } else { -1 };
        }
    }
    let mut map = vec![majority.to_le_bytes(); n];
    let mut total = 0u64;
    let mut same = 0u64;
    for d in drawings {
        for r in d.records.chunks_exact(16) {
            let p = Point::from_le_bytes(r.try_into().unwrap());
            if p.major == 12 {
                continue;
            }
            if u32::from(p.x) >= o.width.div_ceil(8) * 128
                || u32::from(p.y) >= o.height.div_ceil(8) * 128
            {
                return Ok(Vec::new());
            }
            let k = key(p.x, p.y, o);
            let v = geometry(p).to_le_bytes();
            total += 1;
            same += u64::from(map[k] == v);
            map[k] = v;
        }
        // Even if every remaining record matched, this field could
        // no longer reach the required 75% agreement.
        if total - same > records / 4 {
            return Ok(Vec::new());
        }
    }
    if same * 4 < total * 3 || total == 0 {
        return Ok(Vec::new());
    }
    let table = z.compress(map.as_flattened(), 3)?;
    if (table.len() as u64) * 8 > same {
        return Ok(Vec::new());
    }
    data.extend_from_slice(&table);
    Ok(map)
}

fn shared(points: &[Point], o: &Options, prior: &[[u8; 4]], meta: &mut Vec<u8>) -> bool {
    if prior.is_empty() {
        return false;
    }
    // Exact fields need no exception plane. Leave the matching prefix
    // implicit until we see the first nonzero correction.
    let Some(first) = points
        .iter()
        .position(|&p| geometry(p) != u32::from_le_bytes(prior[key(p.x, p.y, o)]))
    else {
        meta[0] |= 32 | 64;
        return true;
    };
    let start = meta.len();
    meta.resize(start + 4 * first, 0);
    let mut hits = first;
    for &p in &points[first..] {
        let d = geometry(p) ^ u32::from_le_bytes(prior[key(p.x, p.y, o)]);
        hits += usize::from(d == 0);
        put_u32(meta, d);
    }
    if hits * 4 < points.len() * 3 {
        meta.truncate(start);
        return false;
    }
    meta[0] |= 32;
    true
}

fn field(points: &[Point], o: &Options, meta: &mut Vec<u8>) -> bool {
    let n = points.len();
    if n < 512
        || points
            .windows(2)
            .filter(|w| geometry(w[0]) == geometry(w[1]))
            .count()
            * 3
            < n
    {
        return false;
    }
    let mut axes = vec![u32::MAX; axis_len(o)];
    let cols = axis_cols(o);
    for &p in points {
        let v = geometry(p);
        for idx in [usize::from(p.x >> 3), cols + usize::from(p.y >> 3)] {
            axes[idx] = axes[idx].min(v);
        }
    }
    let mut errors = Vec::with_capacity(n);
    let mut hits = 0;
    for &p in points {
        let pred = axes[usize::from(p.x >> 3)].max(axes[cols + usize::from(p.y >> 3)]);
        let diff = geometry(p) ^ pred;
        hits += usize::from(diff == 0);
        errors.push(diff);
    }
    if hits * 2 < n {
        return false;
    }
    for &v in &axes {
        put_u32(meta, v)
    }
    for v in errors {
        put_u32(meta, v)
    }
    true
}
fn recover_field(points: &mut [Point], o: &Options, meta: &mut &[u8]) -> Result<()> {
    let cols = axis_cols(o);
    let (axes, rest) = meta.split_at_checked(4 * axis_len(o)).ok_or(BAD)?;
    let (errors, rest) = rest.split_at_checked(4 * points.len()).ok_or(BAD)?;
    for (p, d) in points.iter_mut().zip(errors.chunks_exact(4)) {
        let x = read_u32(axes, usize::from(p.x >> 3) * 4);
        let y = read_u32(axes, (cols + usize::from(p.y >> 3)) * 4);
        assign(p, x.max(y) ^ read_u32(d, 0));
    }
    *meta = rest;
    Ok(())
}

// Small sets of recurring colors are much cheaper as single symbols.
// Abandon this path early for detailed textures.
fn indexed(points: &[Point], meta: &mut Vec<u8>) -> bool {
    // At most 128 colors. Linear probing always has an empty slot.
    // IDs follow first occurrence, regardless of collisions.
    let mut keys = [0u32; 256];
    let mut slots = [0u8; 256];
    let mut ids = Vec::with_capacity(points.len());
    let mut colors = Vec::new();
    let limit = 128.min(points.len() / 8 + 1);
    for p in points {
        let color = [p.r, p.g, p.b, p.a];
        let key = u32::from_le_bytes(color);
        let mut slot = (key.wrapping_mul(0x9e37_79b9) >> 24) as usize;
        while slots[slot] != 0 && keys[slot] != key {
            slot = (slot + 1) & 255;
        }
        if slots[slot] == 0 {
            let next = colors.len() / 4;
            if next >= limit {
                return false;
            }
            slots[slot] = next as u8 + 1;
            keys[slot] = key;
            colors.extend_from_slice(&color);
        }
        ids.push(slots[slot] - 1)
    }
    meta.push((colors.len() / 4) as u8);
    meta.extend_from_slice(&colors);
    meta.extend_from_slice(&ids);
    true
}
fn recover_colors(points: &mut [Point], meta: &mut &[u8]) -> Result<()> {
    let (&len, rest) = meta.split_first().ok_or(BAD)?;
    let (pal, rest) = rest.split_at_checked(usize::from(len) * 4).ok_or(BAD)?;
    let (ids, rest) = rest.split_at_checked(points.len()).ok_or(BAD)?;
    for (p, &id) in points.iter_mut().zip(ids) {
        let j = usize::from(id) * 4;
        let t = pal.get(j..j + 4).ok_or(BAD)?;
        [p.r, p.g, p.b, p.a] = [t[0], t[1], t[2], t[3]];
    }
    *meta = rest;
    Ok(())
}

// Coverage and depth are already known. A dyadic frontier only needs
// three channels of history; carry no position or distance in this mode.
fn paint<const DEC: bool>(points: &mut [Point], planes: &mut Planes, top: &mut [u32]) {
    let [_, _, _, green, red, blue, alpha, _, _] = planes;
    let mut left = [0u32; 8];
    top.fill(0);
    for ((((p, g), r), b), a) in points.iter_mut().zip(green).zip(red).zip(blue).zip(alpha) {
        let k = level(*p);
        let size = SIDE[k];
        let x = usize::from(p.x >> 4);
        let y = usize::from((p.y >> 4) & 7);
        let u = left[y];
        let v = top[x];
        let rgb = if u == 0 || v == 0 {
            u | v
        } else {
            (u | v) - (((u ^ v) & 0x00fe_fefe) >> 1)
        };
        let phase = p.x & 24 == 24 && u != 0;
        step::<DEC>(&mut p.g, g, rgb as u8);
        let chroma = if phase { u } else { rgb };
        let d = p.g.wrapping_sub(chroma as u8);
        step::<DEC>(&mut p.a, a, 255);
        step::<DEC>(&mut p.r, r, ((chroma >> 8) as u8).wrapping_add(d));
        let adjust = if phase && *a == 0 {
            0
        } else {
            (*r as i8 / 2) as u8
        };
        step::<DEC>(
            &mut p.b,
            b,
            ((chroma >> 16) as u8).wrapping_add(d).wrapping_sub(adjust),
        );
        let value = u32::from_le_bytes([p.g, p.r, p.b, 0]);
        let i = x - size / 2;
        let j = y - size / 2;
        match k {
            0 => {
                top[i] = value;
                left[j] = value;
            }
            1 => {
                top[i..i + 2].fill(value);
                left[j..j + 2].fill(value);
            }
            2 => {
                top[i..i + 4].fill(value);
                left[j..j + 4].fill(value);
            }
            _ => {
                top[i..i + 8].fill(value);
                left.fill(value);
            }
        }
    }
}

fn predict<const DEC: bool, const FORWARD: bool>(
    points: &mut [Point],
    planes: &mut Planes,
    gain: i32,
    flat: bool,
    palette: bool,
    top: &mut [Point],
) {
    // Specialize the common inner loops once per drawing. A complete
    // field and palette need no spatial prediction at all.
    if !FORWARD && flat && palette {
        return;
    }
    match (flat, palette) {
        (true, false) => predict_inner::<DEC, FORWARD, true, false>(points, planes, gain, top),
        (false, false) => predict_inner::<DEC, FORWARD, false, false>(points, planes, gain, top),
        (false, true) => predict_inner::<DEC, FORWARD, false, true>(points, planes, gain, top),
        (true, true) => predict_inner::<DEC, FORWARD, true, true>(points, planes, gain, top),
    }
}
fn predict_inner<const DEC: bool, const FORWARD: bool, const FLAT: bool, const PALETTE: bool>(
    points: &mut [Point],
    planes: &mut Planes,
    gain: i32,
    top: &mut [Point],
) {
    let [dx, dy, z, g, r, b, a, angle, hi] = planes;
    top.fill(Point::default());
    let mut corner = [Point::default(); 8];
    let mut left = [Point::default(); 8];
    let mut last = Point {
        z: 32768,
        dx: 128,
        dy: 128,
        a: 255,
        ..Default::default()
    };
    for (i, p) in points.iter_mut().enumerate() {
        let size = SIDE[level(*p)];
        let x = usize::from(p.x) >> 4;
        let y = usize::from(p.y) >> 4;
        let u = left[y & 7];
        let v = top[x];
        let dist = |q: Point| u32::from(q.x.abs_diff(p.x)) + u32::from(q.y.abs_diff(p.y));
        let l = dist(u);
        let t = dist(v);
        let near = if l.min(t) > size as u32 * 32 + 48 {
            last
        } else if l <= t {
            u
        } else {
            v
        };
        let both = l.max(t) <= size as u32 * 24 + 16;
        let (u, v) = if both { (u, v) } else { (near, near) };
        let c = corner[y & 7];
        let aligned = l == 16
            && t == 16
            && size == 1
            && c.x.wrapping_add(16) == p.x
            && c.y.wrapping_add(16) == p.y;
        let affine = |a: u8, b: u8, d: u8| a.wrapping_add(b).wrapping_sub(d);
        let guide = |a: u8, b: u8, d: u8, fallback: u8| {
            if aligned {
                affine(a, b, d)
            } else if !FORWARD && both {
                avg(a, b)
            } else {
                fallback
            }
        };
        if !FLAT {
            step::<DEC>(&mut p.dx, &mut dx[i], guide(u.dx, v.dx, c.dx, near.dx));
            step::<DEC>(&mut p.dy, &mut dy[i], guide(u.dy, v.dy, c.dy, near.dy));
            // Forward-difference fits use a one-sided derivative. For a smooth
            // centered gradient, integrate the two endpoint slopes instead.
            let z0 = if FORWARD && aligned {
                i32::from(u.z) + i32::from(v.z) - i32::from(c.z)
            } else if !FORWARD && both {
                (depth::<false>(u, *p, gain) + depth::<false>(v, *p, gain) + 1) >> 1
            } else {
                depth::<FORWARD>(near, *p, gain)
            } as u16;
            if DEC {
                p.z = z0.wrapping_add(crate::grid::unzig(u16::from_le_bytes([z[i], hi[i]])));
            } else {
                [z[i], hi[i]] = crate::grid::zig(p.z.wrapping_sub(z0)).to_le_bytes();
            }
        }
        if FORWARD {
            step::<DEC>(
                &mut p.angle,
                &mut angle[i],
                guide(u.angle, v.angle, c.angle, near.angle),
            )
        }
        if !PALETTE {
            let color = |a: u8, b: u8, d: u8| {
                if FORWARD && aligned {
                    affine(a, b, d)
                } else {
                    avg(a, b)
                }
            };
            step::<DEC>(
                &mut p.a,
                &mut a[i],
                if FORWARD { color(u.a, v.a, c.a) } else { 255 },
            );
            step::<DEC>(&mut p.g, &mut g[i], color(u.g, v.g, c.g));
            // Adjacent fine pixels in the same horizontal chroma pair can
            // share R-G and B-G even across a large luminance change.
            let phase = !FORWARD && p.x & 24 == 24 && l == 16;
            let chroma = |a: u8, b: u8, d: u8| {
                if phase {
                    a.wrapping_sub(u.g).wrapping_add(p.g)
                } else {
                    color(a, b, d).wrapping_add(g[i])
                }
            };
            let red = if FORWARD {
                color(u.r, v.r, c.r)
            } else {
                chroma(u.r, v.r, c.r)
            };
            step::<DEC>(&mut p.r, &mut r[i], red);
            let adjust = if FORWARD || (phase && a[i] == 0) {
                0
            } else {
                (r[i] as i8) / 2
            };
            step::<DEC>(
                &mut p.b,
                &mut b[i],
                chroma(u.b, v.b, c.b).wrapping_sub(adjust as u8),
            );
        }
        corner[y & 7] = top[x];
        if size == 1 {
            top[x] = *p;
            left[y & 7] = *p;
        } else {
            let x0 = x - size / 2;
            let y0 = (y & 7) - size / 2;
            top[x0..x0 + size].fill(*p);
            left[y0..y0 + size].fill(*p);
        }
        last = *p;
    }
}

#[inline]
fn mag(x: u8) -> u8 {
    (x as i8).unsigned_abs()
}
#[inline]
fn band(x: u8) -> usize {
    (x > 1) as usize + (x > 5) as usize + (x > 18) as usize
}

// Load opacity with the other lane inputs, independent of chroma phase.
#[inline]
fn chroma_class(phase: bool, alpha: u8) -> usize {
    if phase {
        2
    } else {
        usize::from(alpha != 0)
    }
}

// One schedule for both directions. Context selectors may see earlier
// residual planes, but never require a loop-carried symbol dependency.
macro_rules! lanes {
    ($op:ident,$planes:ident,$points:ident,$meta:ident,$body:ident,$fwd:ident) => {{
        let [dx, _, z, g, r, b, a, angle, _] = $planes;
        let fine = |i: usize| usize::from($points[i].x & 8 == 0);
        $op!(2, dx, |i, _| fine(i), $meta, $body);
        let rough = |i: usize| {
            let t = mag(dx[i] << 4).max(mag(dx[i] & 240));
            usize::from(t != 0) + usize::from(t > 16) + usize::from(t > 48)
        };
        $op!(8, z, |i, _| fine(i) * 4 + rough(i), $meta, $body);
        if $fwd {
            $op!(
                8,
                angle,
                |i, _| 4 * fine(i)
                    + usize::from(dx[i] & 15 != 0)
                    + 2 * usize::from(dx[i] & 240 != 0),
                $meta,
                $body
            );
        }
        $op!(
            4,
            a,
            |i, _| 2 * fine(i) + usize::from(z[i] > 8),
            $meta,
            $body
        );
        $op!(
            4,
            g,
            |i, _| 2 * fine(i) + usize::from(a[i] != 0),
            $meta,
            $body
        );
        let class = |i: usize| chroma_class(!$fwd && $points[i].x & 24 == 24, a[i]);
        $op!(12, r, |i, _| 4 * class(i) + band(mag(g[i])), $meta, $body);
        $op!(
            12,
            b,
            |i, _| 4 * class(i) + band(mag(r[i]).max(mag(g[i]) >> 1)),
            $meta,
            $body
        );
    }};
}
macro_rules! colors {
    ($op:ident,$planes:ident,$points:ident,$meta:ident,$body:ident) => {{
        let [_, _, _, g, r, b, a, _, _] = $planes;
        $op!(4, g, |i, _| level($points[i]), $meta, $body);
        let class = |i: usize| chroma_class($points[i].x & 24 == 24, a[i]);
        $op!(12, r, |i, _| 4 * class(i) + band(mag(g[i])), $meta, $body);
        $op!(
            12,
            b,
            |i, _| 4 * class(i) + band(mag(r[i]).max(mag(g[i]) >> 1)),
            $meta,
            $body
        );
    }};
}

pub(super) fn encode(
    src: &[u8],
    o: &Options,
    z: &mut ZstdCodec,
    prior: &[[u8; 4]],
) -> Result<Vec<u8>> {
    let mut meta = Vec::new();
    let Some((mut points, fwd)) = arrange(src, o, &mut meta) else {
        return Ok(Vec::new());
    };
    let n = points.len();
    let flat = !fwd && (shared(&points, o, prior, &mut meta) || field(&points, o, &mut meta));
    let palette = indexed(&points, &mut meta);
    meta[0] |= u8::from(flat) << 3 | u8::from(palette) << 4;
    let mut planes = Planes::default();
    let width = o.width.next_multiple_of(8) as usize;
    let dense = flat && !palette && n >= SHORT;
    let separate = !flat && n < SHORT;
    prepare_planes(&mut planes, n, dense);
    // With a complete geometry field the extension codes only paint.
    // Otherwise it keeps the two short slope planes separate.
    if dense || separate {
        meta[0] |= EXTENDED;
    }
    if dense {
        paint::<false>(&mut points, &mut planes, &mut vec![0; width]);
    } else {
        let mut top = vec![Point::default(); width];
        if fwd {
            let gain = depth_gain(&points);
            meta.push(gain);
            predict::<false, true>(
                &mut points,
                &mut planes,
                i32::from(gain),
                flat,
                palette,
                &mut top,
            )
        } else {
            predict::<false, false>(&mut points, &mut planes, 0, flat, palette, &mut top)
        }
    }
    let [x, y, _, _, _, _, _, _, high] = &mut planes;
    if !dense {
        meta.extend_from_slice(high);
    }
    // Pack two small signed slopes into a joint alphabet, escaping
    // larger corrections into the compressed metadata.
    let mut tail = Vec::new();
    if separate {
        meta.extend_from_slice(y);
    } else if !flat {
        for (p, &q) in x.iter_mut().zip(y.iter()) {
            if mag(*p) >= 8 || mag(q) >= 8 {
                tail.extend_from_slice(&[*p, q]);
                *p = 0x88
            } else {
                *p = (*p & 15) | (q << 4)
            }
        }
    }
    let mut body = Vec::with_capacity(n * 3);
    let mut slots = Vec::new();
    macro_rules! put {
        ($n:literal,$v:ident,$ctx:expr,$meta:ident,$body:ident) => {
            entropy::encode::<$n>($v, $ctx, &mut $meta, &mut $body, &mut slots)
        };
    }
    if dense {
        meta.extend_from_slice(&planes[6]);
        let slabs = &mut planes;
        colors!(put, slabs, points, meta, body);
    } else if n < SHORT {
        // Avoid building dozens of tables for a short drawing.
        meta[0] |= 4;
        for j in [0, 2, 3, 4, 5, 6, 7] {
            meta.extend_from_slice(&planes[j])
        }
    } else {
        let slabs = &mut planes;
        lanes!(put, slabs, points, meta, body, fwd);
    }
    meta.extend_from_slice(&tail);
    // Small packets favor a short match search. For a larger header the
    // additional matches usually pay for a slightly longer search.
    let header = z.compress(
        &meta,
        if n < 4096 {
            2
        } else if n < SHORT {
            5
        } else {
            3
        },
    )?;
    let mut packet = Vec::with_capacity(4 + header.len() + body.len());
    put_u32(&mut packet, header.len() as u32);
    packet.extend_from_slice(&header);
    packet.extend_from_slice(&body);
    Ok(packet)
}

// Stable counting scatter. The fitter appends raster-ordered contours
// after all Morton-ordered surface points *before* its stable depth sort.
fn scatter(
    points: &[Point],
    mut ink: Vec<Point>,
    count: usize,
    out: &mut Vec<u8>,
    hist: &mut Vec<u32>,
) -> Result<()> {
    let (mut lo, mut hi) = (u16::MAX, 0);
    for p in points.iter().chain(&ink) {
        lo = lo.min(p.z);
        hi = hi.max(p.z)
    }
    // Registered video fits usually lie on one plane. Stable sorting
    // then leaves every surface sample in its original order.
    ink.sort_unstable_by_key(|p| (u32::from(p.y) << 16) + u32::from(p.x));
    out.resize(count * 16, 0);
    if lo == hi {
        for (p, slot) in points.iter().chain(&ink).zip(out.chunks_exact_mut(16)) {
            p.write_le_bytes(slot.try_into().unwrap());
        }
        return Ok(());
    }
    hist.clear();
    hist.resize(usize::from(hi - lo) + 1, 0);
    for p in points.iter().chain(&ink) {
        hist[usize::from(hi - p.z)] += 1;
    }
    let mut pos = 0;
    for h in hist.iter_mut() {
        let a = *h;
        *h = pos;
        pos += a
    }
    for &p in points.iter().chain(&ink) {
        let h = &mut hist[usize::from(hi - p.z)];
        let at = *h as usize * 16;
        *h += 1;
        p.write_le_bytes((&mut out[at..at + 16]).try_into().unwrap());
    }
    Ok(())
}

// Per-reader storage, not thread-local: parallel readers never contend
// and peak capacity is reclaimed when the decoder is dropped.
#[derive(Default)]
pub(super) struct Scratch {
    raw: Vec<u8>,
    points: Vec<Point>,
    planes: Planes,
    top: Vec<Point>,
    colors: Vec<u32>,
    histogram: Vec<u32>,
    tables: Vec<u32>,
    selectors: Vec<u16>,
}

impl Scratch {
    pub(super) fn decode(
        &mut self,
        packet: &[u8],
        count: usize,
        o: &Options,
        z: &mut ZstdCodec,
        out: &mut Vec<u8>,
        prior: &[[u8; 4]],
    ) -> Result<()> {
        let ink = self.restore(packet, count, o, z, prior)?;
        scatter(&self.points, ink, count, out, &mut self.histogram)
    }

    // Projected tiles have no overlays or depth ordering. Hand their
    // restored cells directly to the camera predictor, avoiding an extra
    // 16-byte serialization, copy and unpack for every record.
    pub(super) fn cells(
        &mut self,
        packet: &[u8],
        count: usize,
        o: &Options,
        z: &mut ZstdCodec,
    ) -> Result<&[Point]> {
        let ink = self.restore(packet, count, o, z, &[])?;
        check(
            ink.is_empty() && self.points.len() == count,
            "SplatReel projected layers",
        )?;
        Ok(&self.points)
    }

    fn restore(
        &mut self,
        packet: &[u8],
        count: usize,
        o: &Options,
        z: &mut ZstdCodec,
        prior: &[[u8; 4]],
    ) -> Result<Vec<Point>> {
        check(packet.len() > 4, "SplatReel surface header")?;
        let (header, mut body) = packet[4..]
            .split_at_checked(read_u32(packet, 0) as usize)
            .ok_or(BAD)?;
        let len = z.frame_content_size(header)?;
        // At most 17 geometry bytes/tile, one high byte and up to two slope escape bytes per point,
        // an optional occupancy mask plus twelve bytes per overlay, bounded tables and framing.
        let tiles = u64::from(o.width.div_ceil(8)) * u64::from(o.height.div_ceil(8));
        check(
            len >= 21 && len <= tiles * 17 + 16 * count as u64 + 4 * axis_len(o) as u64 + 32768,
            "SplatReel surface size",
        )?;
        let Self {
            raw,
            points,
            planes,
            top,
            colors,
            tables,
            selectors,
            ..
        } = self;

        raw.resize(len as usize, 0);
        z.decompress_exact(header, raw)?;
        let mut meta = &raw[..];
        let n = read_u32(meta, 1) as usize;
        let extended = meta[0] & EXTENDED != 0;
        check(n > 0 && n <= count, "SplatReel surface type")?;
        let flat = meta[0] & 8 != 0;
        let dense = extended && flat;
        let separate = extended && !flat;
        let shared = meta[0] & 32 != 0;
        let exact = meta[0] & 64 != 0;
        check(
            (!shared || (flat && !prior.is_empty())) && (!exact || shared),
            "SplatReel shared field",
        )?;
        let palette = meta[0] & 16 != 0;
        let compact = meta[0] & 4 != 0;
        let edges = meta[0] & 1 != 0;
        let fwd = meta[0] & 2 != 0;
        expand(&mut meta, o, n, points)?;
        check(edges == (n < count), "SplatReel layer count")?;
        let (overlay, rest) = if edges {
            let mask = if *meta.first().ok_or(BAD)? & 4 != 0 {
                n.div_ceil(8)
            } else {
                32
            };
            meta.split_at_checked(1 + mask + 12 * (count - n))
                .ok_or(BAD)?
        } else {
            (&[][..], meta)
        };
        let mut rest = rest;
        if shared {
            if exact {
                for p in points.iter_mut() {
                    assign(p, u32::from_le_bytes(prior[key(p.x, p.y, o)]))
                }
            } else {
                let (fix, tail) = rest.split_at_checked(n * 4).ok_or(BAD)?;
                for (p, d) in points.iter_mut().zip(fix.chunks_exact(4)) {
                    assign(
                        p,
                        u32::from_le_bytes(prior[key(p.x, p.y, o)]) ^ read_u32(d, 0),
                    )
                }
                rest = tail;
            }
        } else if flat {
            recover_field(points, o, &mut rest)?
        }
        if palette {
            recover_colors(points, &mut rest)?
        }
        let (gain, rest) = if fwd {
            let (&gain, r) = rest.split_first().ok_or(BAD)?;
            check(gain <= 127, "SplatReel gradient gain")?;
            (i32::from(gain), r)
        } else {
            (0, rest)
        };
        let (aux, rest) = rest.split_at_checked(n).ok_or(BAD)?;
        check(
            !dense || (!palette && !fwd && !compact),
            "Invalid paint mode",
        )?;
        meta = rest;
        prepare_planes(planes, n, dense);
        // The auxiliary plane is alpha for paint, depth high byte otherwise.
        planes[if dense { 6 } else { 8 }].copy_from_slice(aux);
        if separate {
            check(compact, "Invalid slope mode")?;
            let (lane, rest) = meta.split_at_checked(n).ok_or(BAD)?;
            planes[1].copy_from_slice(lane);
            meta = rest;
        }
        if compact {
            for j in [0, 2, 3, 4, 5, 6, 7] {
                let (lane, rest) = meta.split_at_checked(n).ok_or(BAD)?;
                planes[j].copy_from_slice(lane);
                meta = rest;
            }
        } else {
            macro_rules! get {
                ($n:literal, $v:ident, $ctx:expr, $m:ident, $b:ident) => {
                    entropy::decode::<$n>($v, $ctx, &mut $m, &mut $b, tables, selectors)?
                };
            }
            if dense {
                colors!(get, planes, points, meta, body);
            } else {
                lanes!(get, planes, points, meta, body, fwd);
            }
        }
        let [x, y, _, _, _, _, _, _, _] = planes;
        if !dense && !separate && (!flat || x.contains(&0x88)) {
            for (p, q) in x.iter_mut().zip(y.iter_mut()) {
                if *p == 0x88 {
                    let (&[u, v], rest) = meta.split_first_chunk::<2>().ok_or(BAD)?;
                    meta = rest;
                    *p = u;
                    *q = v;
                } else {
                    *q = ((*p as i8) >> 4) as u8;
                    *p = (((*p << 4) as i8) >> 4) as u8;
                }
            }
        }
        check(
            meta.is_empty() && body.is_empty(),
            "Trailing SplatReel surface data",
        )?;
        let width = o.width.next_multiple_of(8) as usize;
        if dense {
            colors.resize(width, 0);
            paint::<true>(points, planes, colors);
        } else {
            top.resize(width, Point::default());
            if fwd {
                predict::<true, true>(points, planes, gain, flat, palette, top)
            } else {
                predict::<true, false>(points, planes, 0, flat, palette, top)
            }
        }
        if edges {
            get_ink(points, overlay, count - n)
        } else {
            Ok(Vec::new())
        }
    }
}
