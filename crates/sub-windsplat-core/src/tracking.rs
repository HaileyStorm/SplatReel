use alloc::vec;
use alloc::vec::Vec;

use crate::codec::FrameEncoder;
use crate::error::{check, Result};
use crate::grid::{Point, Site};
use crate::lattice::{kind, Field, Layout, Lookup, Search, Vec2};
use crate::rans::{self, distance8};
use crate::wire::{put_u32, TrackOptions, TrackStats};

pub const NONE: u32 = u32::MAX;

/// Offline encoder-only persistent trajectory state per site.
#[derive(Clone, Copy, Debug, Default)]
pub struct Trail {
    pub id: u64,
    pub life: u32,
    pub prior: u32,
    pub anchor: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Tracking {
    pub tracks: Vec<Trail>,
    pub key_ids: Vec<u64>,
}

impl Tracking {
    pub fn mark_key(&mut self) {
        self.key_ids.resize(self.tracks.len(), 0);
        for (i, tr) in self.tracks.iter_mut().enumerate() {
            self.key_ids[i] = tr.id;
            tr.anchor = i as u32;
        }
    }

    #[inline(always)]
    pub const fn xy(p: &Point) -> u32 {
        (p.x / 16) as u32 + (((p.y / 16) as u32) << 16)
    }

    #[inline(always)]
    pub const fn diff(a: u32, b: u32) -> Vec2 {
        Vec2 {
            x: (a & 65535) as i32 - (b & 65535) as i32,
            y: (a >> 16) as i32 - (b >> 16) as i32,
        }
    }

    pub fn reset(&mut self) {
        self.tracks.clear();
        self.key_ids.clear();
    }

    pub fn first(&mut self, f: &[Site], index: u32) {
        self.tracks.resize(f.len(), Trail::default());
        for (i, slot) in self.tracks.iter_mut().enumerate() {
            *slot = Trail {
                id: (u64::from(index) << 32) | (i as u64),
                life: 1,
                prior: 0,
                anchor: NONE,
            };
        }
    }

    #[inline]
    pub fn distance(p: &Point, q: &Point, ink: bool) -> u32 {
        let mut cost = 2 * (i32::from(p.g) - i32::from(q.g)).unsigned_abs()
            + distance8(i32::from(p.r) - i32::from(q.r))
            + distance8(i32::from(p.b) - i32::from(q.b));
        if !ink {
            cost += (distance8(i32::from(p.angle) - i32::from(q.angle)) / 2).min(32)
                + 2 * (i32::from(p.major) - i32::from(q.major)).unsigned_abs().min(12);
        }
        cost += ((i32::from(p.a) - i32::from(q.a)).unsigned_abs() / 3).min(18);
        cost
    }

    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        f: &[Site],
        index: u32,
        past_frame: &[Site],
        past: &Lookup,
        field: &Field,
        coarse: &Field,
        stats: &mut TrackStats,
        elapsed: u32,
        prior_ticks: u32,
    ) {
        let velocity = |delta: Vec2| -> Vec2 {
            let scale = |dx: i32| -> i32 {
                ((i64::from(dx) * i64::from(elapsed)) / i64::from(prior_ticks)).clamp(-127, 127)
                    as i32
            };
            Vec2 {
                x: scale(delta.x),
                y: scale(delta.y),
            }
        };

        #[derive(Clone, Copy)]
        struct Pair {
            error: u32,
            other: u32,
        }
        let mut parent = vec![
            Pair {
                error: u32::MAX,
                other: 0,
            };
            f.len()
        ];
        let mut child = vec![
            Pair {
                error: u32::MAX,
                other: 0,
            };
            past_frame.len()
        ];

        let current = Lookup::new(past.g, f);
        let mut forward = vec![NONE; current.raster.len() * 2];
        for (j, tr) in self.tracks.iter().enumerate() {
            if tr.life < 2 {
                continue;
            }
            let s = &past_frame[j];
            let p = &s.p;
            let v = velocity(Self::diff(Self::xy(p), tr.prior));
            let x = i32::from(p.x / 16) + v.x;
            let y = i32::from(p.y / 16) + v.y;
            if (x as u32) >= past.g.width || (y as u32) >= past.g.height {
                continue;
            }
            let at = current.offset(x as u32, y as u32);
            if at == 0 {
                continue;
            }
            let slot = &mut forward[2 * at + usize::from(kind(s, past.g) == 4)];
            if *slot == NONE || tr.life > self.tracks[*slot as usize].life {
                *slot = j as u32;
            }
        }

        for (i, s) in f.iter().enumerate() {
            let p = &s.p;
            let k = kind(s, past.g);
            let ink = k == 4;
            let x = i32::from(p.x / 16);
            let y = i32::from(p.y / 16);
            let t = field.tile(p);
            let mut v = field.get(t);
            let alt = coarse.get(t);
            let linked = field.data[2 * field.count + t] != 0;
            if !linked {
                v = alt;
            }

            let try_pair = |j: usize, parent: &mut [Pair], child: &mut [Pair]| {
                let r = &past_frame[j];
                let q = &r.p;
                if kind(r, past.g) != k {
                    return;
                }
                let dx = i32::from(q.x / 16) - x;
                let dy = i32::from(q.y / 16) - y;
                let mut err = Self::distance(p, q, ink);
                if err > 52 {
                    return;
                }
                let offset = ((dx - v.x).abs() + (dy - v.y).abs())
                    .min((dx - alt.x).abs() + (dy - alt.y).abs());
                let mut penalty = (offset * 3).min((dx.abs() + dy.abs()) * 2 + 4).min(28);
                let tr = &self.tracks[j];
                if tr.life > 1 {
                    let speed = velocity(Self::diff(tr.prior, Self::xy(q)));
                    penalty = penalty.min(2 * ((dx - speed.x).abs() + (dy - speed.y).abs()));
                }
                err += penalty as u32;
                if err > 52 {
                    return;
                }
                let improve = |choice: &mut Pair, candidate: u32| {
                    if err < choice.error {
                        *choice = Pair {
                            error: err,
                            other: candidate,
                        };
                    } else if err == choice.error && choice.other != candidate {
                        choice.other = NONE;
                    }
                };
                improve(&mut parent[i], j as u32);
                improve(&mut child[j], i as u32);
            };

            let sample = |dx: i32, dy: i32, parent: &mut [Pair], child: &mut [Pair]| {
                if let Some(j) = past.find_idx(x + dx, y + dy, ink) {
                    try_pair(j, parent, child);
                }
            };

            sample(v.x, v.y, &mut parent, &mut child);
            if v.x != 0 || v.y != 0 {
                sample(0, 0, &mut parent, &mut child);
            }
            if v.x != alt.x || v.y != alt.y {
                sample(alt.x, alt.y, &mut parent, &mut child);
            }
            let adv = forward[2 * current.offset(x as u32, y as u32) + usize::from(ink)];
            if adv != NONE {
                try_pair(adv as usize, &mut parent, &mut child);
            }
            if parent[i].error > 6 {
                let step = if ink { 1i32 } else { 1i32 << k };
                sample(v.x - step, v.y, &mut parent, &mut child);
                sample(v.x + step, v.y, &mut parent, &mut child);
                sample(v.x, v.y - step, &mut parent, &mut child);
                sample(v.x, v.y + step, &mut parent, &mut child);
                if parent[i].error > 12 {
                    sample(v.x - step, v.y - step, &mut parent, &mut child);
                    sample(v.x + step, v.y + step, &mut parent, &mut child);
                    sample(v.x - step, v.y + step, &mut parent, &mut child);
                    sample(v.x + step, v.y - step, &mut parent, &mut child);
                }
            }
        }

        let mut next = vec![Trail::default(); f.len()];
        for i in 0..f.len() {
            let p = parent[i];
            let j = p.other;
            if p.error == u32::MAX || j == NONE || child[j as usize].other != i as u32 {
                next[i] = Trail {
                    id: (u64::from(index) << 32) | (i as u64),
                    life: 1,
                    prior: 0,
                    anchor: NONE,
                };
                continue;
            }
            let old = self.tracks[j as usize];
            let q = &past_frame[j as usize].p;
            next[i] = Trail {
                id: old.id,
                life: old.life + 1,
                prior: Self::xy(q),
                anchor: old.anchor,
            };
            stats.links += 1;
            if Self::xy(q) != Self::xy(&f[i].p) {
                stats.displaced += 1;
            }
            if old.life >= 2 {
                stats.continued += 1;
            }
            stats.longest = stats.longest.max(old.life + 1);
        }
        self.tracks = next;
    }

    pub fn propose<F: FnMut(Vec2)>(
        &self,
        f: &[Site],
        points: &[usize],
        anchor: &[Site],
        count: &mut [u32],
        mut test: F,
    ) -> Result<()> {
        let mut active = Vec::new();
        for &i in points {
            let tr = self.tracks[i];
            if tr.anchor == NONE {
                continue;
            }
            let aidx = tr.anchor as usize;
            check(
                aidx < anchor.len() && aidx < self.key_ids.len() && self.key_ids[aidx] == tr.id,
                "Bad track origin",
            )?;
            let v = Self::diff(Self::xy(&anchor[aidx].p), Self::xy(&f[i].p));
            if v.x.abs() > 127 || v.y.abs() > 127 || (v.x == 0 && v.y == 0) {
                continue;
            }
            let id = ((128 + v.x) + 256 * (128 + v.y)) as u32;
            if count[id as usize] == 0 {
                active.push(id);
            }
            count[id as usize] += tr.life.min(6);
        }
        let n = active.len().min(5);
        if n > 0 {
            active.sort_unstable_by(|&a, &b| {
                count[b as usize]
                    .cmp(&count[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            for &x in &active[..n] {
                test(Vec2 {
                    x: (x & 255) as i32 - 128,
                    y: (x >> 8) as i32 - 128,
                });
            }
        }
        for id in active {
            count[id as usize] = 0;
        }
        Ok(())
    }

    pub(crate) fn propose_u32<F: FnMut(Vec2)>(
        &self,
        f: &[Site],
        points: &[u32],
        anchor: &[Site],
        count: &mut [u32],
        active: &mut Vec<u32>,
        mut test: F,
    ) -> Result<()> {
        active.clear();
        for &i_u32 in points {
            let i = i_u32 as usize;
            let tr = self.tracks[i];
            if tr.anchor == NONE {
                continue;
            }
            let aidx = tr.anchor as usize;
            check(
                aidx < anchor.len() && aidx < self.key_ids.len() && self.key_ids[aidx] == tr.id,
                "Bad track origin",
            )?;
            let v = Self::diff(Self::xy(&anchor[aidx].p), Self::xy(&f[i].p));
            if v.x.abs() > 127 || v.y.abs() > 127 || (v.x == 0 && v.y == 0) {
                continue;
            }
            let id = ((128 + v.x) + 256 * (128 + v.y)) as u32;
            if count[id as usize] == 0 {
                active.push(id);
            }
            count[id as usize] += tr.life.min(6);
        }
        let n = active.len().min(5);
        if n > 0 {
            active.sort_unstable_by(|&a, &b| {
                count[b as usize]
                    .cmp(&count[a as usize])
                    .then_with(|| a.cmp(&b))
            });
            for &x in &active[..n] {
                test(Vec2 {
                    x: (x & 255) as i32 - 128,
                    y: (x >> 8) as i32 - 128,
                });
            }
        }
        for &id in active.iter() {
            count[id as usize] = 0;
        }
        Ok(())
    }
}

/// Cached per-span CSR tile bins and stage-0 (`gains(t, 0)` + `prior`) baseline across guided stages.
pub(crate) struct GuidedSearch<'a> {
    search: Search<'a>,
    base_best: Vec<(i32, u32)>,
    base_vec: Vec<Vec2>,
    stage0_field: Field,
    penalty: i32,
}

impl<'a> GuidedSearch<'a> {
    pub(crate) fn new(
        layout: &'a Layout,
        f: &'a [Site],
        key_frame: &'a [Site],
        key_lookup: &'a Lookup,
        prior: &Field,
        span: u32,
    ) -> Self {
        let search = Search::new(f, key_frame, key_lookup, layout, span);
        let count = search.field.count;
        let penalty = if span == 16 { 72 } else { 64 };
        let mut base_best = vec![(0i32, 0u32); count];
        let mut base_vec = vec![Vec2::default(); count];
        let mut stage0_field = Field::new(layout.grid, span);

        for t in 0..count {
            let pts = search.tile_points(t);
            let mut vector = Vec2::default();
            let mut best = (0i32, 0u32);
            if pts.len() >= 4 {
                best = search.gains(t, Vec2::default());
                let first_p = &f[pts[0] as usize].p;
                let pv = prior.get(prior.tile(first_p));
                if pv.x != 0 || pv.y != 0 {
                    let mut score = search.gains(t, pv);
                    score.0 -= penalty;
                    if score.0 > best.0 {
                        best = score;
                        vector = pv;
                    }
                }
            }
            base_best[t] = best;
            base_vec[t] = vector;
            stage0_field.put_vector(t, vector, best.1);
        }

        Self {
            search,
            base_best,
            base_vec,
            stage0_field,
            penalty,
        }
    }

    #[inline]
    pub(crate) fn stage0(&self) -> &Field {
        &self.stage0_field
    }

    pub(crate) fn run(
        &self,
        track: &Tracking,
        votes: &mut [u32],
        active: &mut Vec<u32>,
    ) -> Result<Field> {
        let count = self.search.field.count;
        let mut field = Field::new(self.search.l.grid, self.search.field.span);
        let penalty = self.penalty;
        for t in 0..count {
            let pts = self.search.tile_points(t);
            let mut vector = self.base_vec[t];
            let mut best = self.base_best[t];
            if pts.len() >= 4 {
                let consider = |v: Vec2| {
                    if v.x == 0 && v.y == 0 {
                        return;
                    }
                    let mut score = self.search.gains(t, v);
                    score.0 -= penalty;
                    if score.0 > best.0 {
                        best = score;
                        vector = v;
                    }
                };
                track.propose_u32(
                    self.search.f,
                    pts,
                    self.search.ref_frame,
                    votes,
                    active,
                    consider,
                )?;
            }
            field.put_vector(t, vector, best.1);
        }
        Ok(field)
    }
}

/// Project trajectory correspondences onto a rate-scored 16px or 32px motion field.
pub fn guided(
    track: Option<&Tracking>,
    layout: &Layout,
    f: &[Site],
    key_frame: &[Site],
    key_lookup: &Lookup,
    prior: &Field,
    span: u32,
) -> Result<Field> {
    let gs = GuidedSearch::new(layout, f, key_frame, key_lookup, prior, span);
    match track {
        None => Ok(gs.stage0_field),
        Some(tr) => {
            let mut votes = vec![0u32; 65536];
            let mut active = Vec::new();
            gs.run(tr, &mut votes, &mut active)
        }
    }
}

/// Encode a WSP4 context-coded lattice packet.
pub fn recode<E: FrameEncoder>(
    l: &Layout,
    residual: &[u8],
    field: &[u8],
    patches: &[u8],
    z: &mut E,
    opt: &TrackOptions,
) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    let coded = rans::context::encode::<false>(residual, l.n, l.split, false);
    put_u32(&mut b, l.split as u32);
    put_u32(&mut b, coded.len() as u32);
    for table in &l.book.table {
        put_u32(&mut b, table.len() as u32);
        for &entry in table {
            put_u32(&mut b, entry);
        }
    }
    b.extend_from_slice(field);
    for &k in &rans::context::RAW_LANES {
        b.extend_from_slice(&residual[k * l.n..(k + 1) * l.n]);
    }
    b.extend_from_slice(&coded);
    b.extend_from_slice(patches);
    let mut packet = z.compress(&b, opt.level)?;
    if opt.tight {
        let max_level = z.max_level();
        for level in [19, 22] {
            if level == opt.level || level > max_level {
                continue;
            }
            z.compress_into_if_smaller(&b, level, &mut packet)?;
        }
    }
    Ok(packet)
}
