//! Optional extra trials on encoder-generated packets. These are all
//! standard SplatReel predictions. The model and references stop at the fitter.
use super::{
    motion, ordered_packet, projected, MOTION, ORDERED, PROJECTED, RAW, RELIEF, REPEAT, TILED,
    VERTEX,
};
use crate::{wire::read_u32, FrameDecoder, FrameEncoder, Options, Result, ZstdCodec};
use alloc::{vec, vec::Vec};

type Packet = (u32, Vec<u8>, bool);

pub(super) fn improve(
    src: &[u8],
    base: &[u8],
    o: &Options,
    z: &mut ZstdCodec,
    mut best: Packet,
    thorough: bool,
) -> Result<Packet> {
    if best.0 == REPEAT {
        return Ok(best);
    }
    let stride = o.stride as usize;
    let try_motion = thorough && best.0 == ORDERED;
    if stride == 32 && src.len() == base.len() {
        let pose = motion::encode::<true>(src, base, z)?;
        if !pose.is_empty() && pose.len() < best.1.len() {
            best = (MOTION, pose, true);
        }
    }
    // Keep the human profile as a candidate before comparing the
    // alternatives. In particular an entropy trial can overturn an
    // apparent win at level 1.
    refine(&mut best, src.len(), z, 7)?;
    if thorough {
        if best.0 == PROJECTED && src.len() >= 1024 * 32 {
            let tile = projected::tile(&best.1, src.len() / 32, o, z)?;
            if !tile.is_empty() && tile.len() < best.1.len() {
                best = (TILED, tile, false);
            }
        }
        // Include the affine model even if the grid heuristic skipped it.
        if try_motion && stride == 32 && !base.is_empty() {
            let trial = motion::encode::<false>(src, base, z)?;
            if !trial.is_empty() && trial.len() < best.1.len() {
                best = (MOTION, trial, true);
            }
        }
        let fast = ordered_packet(src, base, stride, z)?;
        if fast.1.len() < best.1.len() {
            best = fast;
        }
        refine(&mut best, src.len(), z, 11)?;
    }
    Ok(best)
}

fn refine(best: &mut Packet, size: usize, z: &mut ZstdCodec, level: i32) -> Result<()> {
    if best.0 == RAW {
        return Ok(());
    }
    // Surface and tiled packets start with a length-prefixed Zstd frame.
    // Preserve the remaining bytes. Vertex packets instead
    // start with 8 literal mantissa bytes per record. Preserve both layouts.
    let (kind, bytes, _) = best;
    let (start, end) = match *kind {
        RELIEF | TILED => (4, 4 + read_u32(bytes, 0) as usize),
        VERTEX => (size / 4, bytes.len()),
        _ => (0, bytes.len()),
    };
    let frame = &bytes[start..end];
    let mut raw = vec![0; z.frame_content_size(frame)? as usize];
    z.decompress_exact(frame, &mut raw)?;
    let trial = z.compress(&raw, level)?;
    if trial.len() < frame.len() {
        if matches!(*kind, RELIEF | TILED) {
            bytes[..4].copy_from_slice(&(trial.len() as u32).to_le_bytes());
        }
        bytes[start..start + trial.len()].copy_from_slice(&trial);
        bytes.copy_within(end.., start + trial.len());
        bytes.truncate(bytes.len() - (end - start - trial.len()));
    }
    Ok(())
}
