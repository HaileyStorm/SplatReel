use alloc::vec;
use alloc::vec::Vec;

use crate::codec::FrameEncoder;
use crate::error::Result;
use crate::forest;
use crate::grid::{Grid, Site};
use crate::lattice::{Field, PLANES};
use crate::rans;
use crate::wire::{put_u32, read_u32, set_u32, TreeOptions};

pub(crate) struct TreePacketResult {
    pub best: Vec<u8>,
    pub coding: u32,
    pub spatial: u64,
    pub temporal: u64,
    pub splits: u64,
    pub merges: u64,
    pub duplicates: u64,
    pub tested: u32,
}

/// Optimize a single WSP4 packet into a WSP5 footprint quadtree packet.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_tree_packet<E: FrameEncoder>(
    grid: Grid,
    key: bool,
    original_coding: u32,
    n: usize,
    raw: &[u8],
    packet: &[u8],
    sites: &[Site],
    anchor: Option<&forest::Map>,
    opt: &TreeOptions,
    z: &mut E,
) -> Result<TreePacketResult> {
    let mut best = packet.to_vec();
    let mut coding = original_coding;
    let mut spatial = best.len() as u64;
    let mut temporal = best.len() as u64;
    let mut splits = 0u64;
    let mut merges = 0u64;
    let mut duplicates = 0u64;
    let mut tested = 0u32;

    if (original_coding & 1) != 0 {
        let split = read_u32(raw, 0) as usize;
        let mut at = 8usize;
        for _ in 0..5 {
            at += 4 + 4 * read_u32(raw, at) as usize;
        }
        let mut field = Field::new(grid, if (original_coding & 2) != 0 { 16 } else { 32 });
        if !key {
            let flen = field.data.len();
            field.data.copy_from_slice(&raw[at..at + flen]);
            at += flen;
        }

        let mut current =
            forest::Walker::new(grid, &field, None, Some(sites), None, n, split, Vec::new());
        let self_tree = current.encode_range()?;
        if !self_tree.is_empty() {
            tested = 1;
            duplicates = current.tally.duplicates;
            let mut guided_tree = Vec::new();
            if !key {
                if let Some(anc) = anchor {
                    let mut other = forest::Walker::new(
                        grid,
                        &field,
                        Some(anc),
                        Some(sites),
                        None,
                        n,
                        split,
                        Vec::new(),
                    );
                    guided_tree = other.encode_range()?;
                    splits = other.tally.splits;
                    merges = other.tally.merges;
                }
            }

            let color = at + 5 * n;
            let c = read_u32(raw, 4) as usize;
            let max_level = z.max_level();

            let attempt = |addresses: &[u8],
                           mode: u32,
                           detail: Option<&[u8]>,
                           z: &mut E,
                           best: &mut Vec<u8>,
                           coding: &mut u32|
             -> Result<()> {
                if addresses.is_empty() || addresses.len() > 3 * n {
                    return Ok(());
                }
                let mut b = Vec::with_capacity(raw.len());
                b.extend_from_slice(&raw[..at]);
                put_u32(&mut b, addresses.len() as u32);
                b.extend_from_slice(addresses);
                b.extend_from_slice(&raw[at + 3 * n..color]);
                if let Some(det) = detail {
                    set_u32(&mut b, 4, det.len() as u32);
                    b.extend_from_slice(det);
                    b.extend_from_slice(&raw[color + c..]);
                } else {
                    b.extend_from_slice(&raw[color..]);
                }
                let mut compete = |level: i32| -> Result<()> {
                    let packed = z.compress(&b, level)?;
                    if packed.len() < best.len() {
                        *best = packed;
                        *coding = original_coding | 4 | mode;
                    }
                    Ok(())
                };
                compete(opt.level)?;
                if opt.tight {
                    for level in [19, 22] {
                        if level != opt.level && level <= max_level {
                            compete(level)?;
                        }
                    }
                }
                Ok(())
            };

            attempt(&self_tree, 0, None, z, &mut best, &mut coding)?;
            spatial = best.len() as u64;
            attempt(&guided_tree, 8, None, z, &mut best, &mut coding)?;
            temporal = best.len() as u64;

            let mut residual = vec![0u8; PLANES * n];
            for (zlane, &k) in rans::context::RAW_LANES.iter().enumerate() {
                residual[k * n..(k + 1) * n]
                    .copy_from_slice(&raw[at + zlane * n..at + (zlane + 1) * n]);
            }
            rans::context::decode::<false>(&raw[color..color + c], &mut residual, n, split, None)?;
            let detail = rans::context::encode::<true>(&residual, n, split, false);
            attempt(&self_tree, 16, Some(&detail), z, &mut best, &mut coding)?;
            attempt(&guided_tree, 24, Some(&detail), z, &mut best, &mut coding)?;
        }
    }

    Ok(TreePacketResult {
        best,
        coding,
        spatial,
        temporal,
        splits,
        merges,
        duplicates,
        tested,
    })
}
