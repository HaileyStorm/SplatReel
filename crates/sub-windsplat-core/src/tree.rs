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
    predecoded_residual: Option<&[u8]>,
    map_storage: &mut Vec<u8>,
    models_scratch: &mut Vec<u32>,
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

        let storage = core::mem::take(map_storage);
        let mut current =
            forest::Walker::new(grid, &field, None, Some(sites), None, n, split, storage);
        let self_tree = if current.map.build(sites, split) {
            current.encode_range_prebuilt()?
        } else {
            Vec::new()
        };
        if !self_tree.is_empty() {
            tested = 1;
            duplicates = current.tally.duplicates;
            let mut guided_tree = Vec::new();
            if !key {
                if let Some(anc) = anchor {
                    current.reset_walk(Some(anc));
                    guided_tree = current.encode_range_prebuilt()?;
                    splits = current.tally.splits;
                    merges = current.tally.merges;
                }
            }
            *map_storage = current.map.tree;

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
                    if z.compress_into_if_smaller(&b, level, best)? {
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

            let same_tree = guided_tree == self_tree;
            attempt(&self_tree, 0, None, z, &mut best, &mut coding)?;
            spatial = best.len() as u64;
            if !same_tree {
                attempt(&guided_tree, 8, None, z, &mut best, &mut coding)?;
            }
            temporal = best.len() as u64;

            let mut local_residual = Vec::new();
            let residual_slice: &[u8] = if let Some(res) = predecoded_residual {
                res
            } else {
                local_residual.resize(PLANES * n, 0);
                for (zlane, &k) in rans::context::RAW_LANES.iter().enumerate() {
                    local_residual[k * n..(k + 1) * n]
                        .copy_from_slice(&raw[at + zlane * n..at + (zlane + 1) * n]);
                }
                rans::context::decode::<false>(
                    &raw[color..color + c],
                    &mut local_residual,
                    n,
                    split,
                    Some(models_scratch),
                )?;
                &local_residual
            };
            let detail = rans::context::encode::<true>(residual_slice, n, split, false);
            attempt(&self_tree, 16, Some(&detail), z, &mut best, &mut coding)?;
            if !same_tree {
                attempt(&guided_tree, 24, Some(&detail), z, &mut best, &mut coding)?;
            }
        } else {
            *map_storage = current.map.tree;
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
