//! Try independent predictors for contiguous runs in painter order. Detection
//! only proposes boundaries. The encoder always charges the full wire cost.
use super::{compress, trials, valid_kind, Inverse, REGIONS, REPEAT};
use crate::{
    error::{check, Error, Result},
    wire::{put_u32, read_u32},
    Options, ZstdCodec,
};
use alloc::{vec, vec::Vec};
use core::cmp::Reverse;

const MAX_PARTS: usize = 4;
const HEADER: usize = 9;
const BAD: Error = Error::Invalid("Invalid SplatReel region");
const BLOCK: usize = 128;
const SAMPLES: usize = 32;

// Per-lane spatial and temporal change counts in a strip of records. A
// different layer, a switch between moving and static geometry, or a change
// in precision often changes several of these rates at once.
fn signature(src: &[u8], base: &[u8], w: usize, start: usize) -> [u8; 64] {
    let mut changes = [0; 64];
    for i in (start + 1..start + BLOCK).step_by(BLOCK / SAMPLES) {
        let p = i * w;
        for k in 0..w {
            let a = src[p + k];
            changes[k] += u8::from(a != src[p - w + k]);
            changes[32 + k] += u8::from(base.get(p + k).is_some_and(|&b| a != b));
        }
    }
    changes
}

fn boundaries(src: &[u8], base: &[u8], w: usize) -> Vec<usize> {
    let n = src.len() / w;
    let mut cuts = vec![0, n];
    if src.len() == base.len() {
        let same = src.chunks_exact(w).zip(base.chunks_exact(w));
        let prefix = same.clone().take_while(|(a, b)| a == b).count();
        let suffix = same.rev().take_while(|(a, b)| a == b).count();
        // Exact edges get priority over nearby statistical estimates.
        if (BLOCK..=n - BLOCK).contains(&prefix) {
            cuts.push(prefix);
        }
        if suffix >= BLOCK && cuts.iter().all(|x| x.abs_diff(n - suffix) >= BLOCK) {
            cuts.push(n - suffix);
        }
    }
    let mut candidates = Vec::new();
    let mut previous = signature(src, base, w, 0);
    for pos in (BLOCK..=n - BLOCK).step_by(BLOCK) {
        let next = signature(src, base, w, pos);
        let score: usize = previous
            .iter()
            .zip(next)
            .map(|(a, b)| usize::from(a.abs_diff(b)))
            .sum();
        if score >= w * SAMPLES / 4 {
            candidates.push((Reverse(score), pos));
        }
        previous = next;
    }
    candidates.sort_unstable();
    for (_, pos) in candidates {
        if cuts.len() > MAX_PARTS {
            break;
        }
        if cuts.iter().all(|x| x.abs_diff(pos) >= 2 * BLOCK) {
            cuts.push(pos);
        }
    }
    cuts.sort_unstable();
    cuts
}

type Packet = (u32, Vec<u8>, bool);

pub(super) fn improve(
    src: &[u8],
    base: &[u8],
    o: &Options,
    z: &mut ZstdCodec,
    prior: &[[u8; 4]],
    whole: Packet,
    lens: [f32; 4],
) -> Result<Packet> {
    let w = o.stride as usize;
    if matches!(whole.0, REPEAT | super::PROJECTED | super::TILED)
        || src.len() < 2 * BLOCK * w
        || whole.1.len() <= 2 * (HEADER + 1)
    {
        return Ok(whole);
    }
    let cuts = boundaries(src, base, w);
    if cuts.len() == 2 {
        return Ok(whole);
    }
    let mut packet = Vec::new();
    let mut depends = false;
    for pair in cuts.windows(2) {
        let start = pair[0] * w;
        let end = pair[1] * w;
        let part = &src[start..end];
        let key = base.get(start..end.min(base.len())).unwrap_or_default();
        let first = compress(part, key, o, z, prior, lens)?;
        let (kind, payload, delta) = trials::improve(part, key, o, z, first, true)?;
        if packet.len() + HEADER + payload.len() >= whole.1.len() {
            return Ok(whole);
        }
        put_u32(&mut packet, (pair[1] - pair[0]) as u32);
        put_u32(&mut packet, payload.len() as u32);
        packet.push(kind as u8 | (u8::from(delta) << 7));
        packet.extend_from_slice(&payload);
        depends |= delta;
    }
    Ok((REGIONS, packet, depends))
}

pub(super) fn decode(
    decoder: &mut Inverse<'_>,
    mut bytes: &[u8],
    base: &[u8],
    count: usize,
    out: &mut Vec<u8>,
) -> Result<()> {
    let w = decoder.options.stride as usize;
    let mut parts = 0;
    let mut depends = false;
    let mut piece = Vec::new();
    out.clear();
    out.reserve(count * w);
    while !bytes.is_empty() {
        let (header, body) = bytes.split_first_chunk::<HEADER>().ok_or(BAD)?;
        let n = read_u32(header, 0) as usize;
        let len = read_u32(header, 4) as usize;
        let kind = u32::from(header[8] & 0x7f);
        let delta = header[8] & 0x80 != 0;
        let start = out.len();
        // Confirm coverage before multiplying untrusted counts. Subpackets
        // never contain regions and can only see their own anchor interval.
        if parts == MAX_PARTS || n == 0 || n > count - start / w || len == 0 || len > n * w {
            return Err(BAD);
        }
        let (payload, rest) = body.split_at_checked(len).ok_or(BAD)?;
        let key = if delta {
            if start >= base.len() {
                return Err(BAD);
            }
            &base[start..(start + n * w).min(base.len())]
        } else {
            &[]
        };
        if !valid_kind(kind, w as u32, len as u32, (n * w) as u32, key.len() as u32) {
            return Err(BAD);
        }
        decoder.expand(kind, payload, key, n, &mut piece)?;
        check(piece.len() == n * w, "SplatReel region length")?;
        out.extend_from_slice(&piece);
        depends |= delta;
        bytes = rest;
        parts += 1;
    }
    check(
        parts >= 2 && out.len() == count * w && depends != base.is_empty(),
        "SplatReel region coverage",
    )
}
