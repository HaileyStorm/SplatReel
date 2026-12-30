#![cfg(feature = "zstd")]

#[cfg(feature = "rayon")]
use sub_windsplat_core::parallel;
#[cfg(feature = "ruzstd")]
use sub_windsplat_core::RuzstdDecoder;
use sub_windsplat_core::{
    accelerate_with, checksum, encode_with, grid::Pose, lattice, ordered, rans, spatial,
    track_with, tree_with, ComputeInput, ComputePatch, ComputeSite, Decoder, Drawing, FrameDecoder,
    FrameEncoder, Grid, Options, Point, Timing, TrackOptions, TreeOptions, WriteSeekSink,
    ZstdCodec,
};

/// Generate a valid 16-byte registered drawing with multi-scale quadtree leaves (scales 0..3),
/// contour ink samples (major=12), smooth motion offset `(dx_px, dy_px)`, multiple depth groups,
/// and deterministic colors/normals.
fn make_registered_frame(
    width: u32,
    height: u32,
    dx_px: i32,
    dy_px: i32,
    frame_idx: u32,
    include_large_cloud: bool,
) -> Vec<u8> {
    let opts = Options {
        stride: 16,
        width,
        height,
        ..Options::default()
    };
    let grid = Grid::new(&opts);
    let mut records: Vec<Point> = Vec::new();

    let mut z_val = 60000u16;
    let tile_cols = grid.width / 8;
    let tile_rows = grid.height / 8;

    for ty in 1..tile_rows.saturating_sub(1) {
        for tx in 1..tile_cols.saturating_sub(1) {
            let bx = (tx * 8) as i32 + dx_px;
            let by = (ty * 8) as i32 + dy_px;
            if bx < 0 || by < 0 || (bx + 8) as u32 > grid.width || (by + 8) as u32 > grid.height {
                continue;
            }
            let bx = bx as u32;
            let by = by as u32;
            let kind_pick = (tx + ty + frame_idx) % 4;

            let emit_leaf = |records: &mut Vec<Point>,
                             x: u32,
                             y: u32,
                             k: u32,
                             z: &mut u16,
                             seed: u32| {
                let half = 1u32 << k;
                let cx = (x * 16 + half * 8) as u16;
                let cy = (y * 16 + half * 8) as u16;
                let mut h = (x.wrapping_sub(dx_px as u32)).wrapping_mul(2654435761)
                    ^ (y.wrapping_sub(dy_px as u32)).wrapping_mul(2246822519)
                    ^ seed.wrapping_mul(3266489917);
                h ^= h >> 16;
                let g = (64 + ((h ^ (frame_idx * 3)) & 127)) as u8;
                let dr = (((h >> 8) & 15) as i32 - 8) as u8;
                let db = (((h >> 12) & 15) as i32 - 8) as u8;
                let r = g.wrapping_add(dr);
                let b = g.wrapping_add(db);
                let major = match k {
                    0 => 18,
                    1 => 34,
                    2 => 66,
                    _ => 130,
                };
                records.push(Point {
                    x: cx,
                    y: cy,
                    z: *z,
                    dx: 128u8.wrapping_add((((h >> 16) & 7) as i32 - 4) as u8),
                    dy: 128u8.wrapping_add((((h >> 20) & 7) as i32 - 4) as u8),
                    major,
                    minor: major - 4,
                    angle: ((h >> 24) & 255) as u8,
                    thickness: 40,
                    r,
                    g,
                    b,
                    a: 254,
                });
                *z = z.saturating_sub(1);
            };

            match kind_pick {
                0 => {
                    if bx.is_multiple_of(8) && by.is_multiple_of(8) {
                        emit_leaf(&mut records, bx, by, 3, &mut z_val, tx * 17 + ty);
                    } else {
                        for sy in 0..8 {
                            for sx in 0..8 {
                                emit_leaf(
                                    &mut records,
                                    bx + sx,
                                    by + sy,
                                    0,
                                    &mut z_val,
                                    (bx + sx) + (by + sy),
                                );
                            }
                        }
                    }
                }
                1 => {
                    if bx.is_multiple_of(4) && by.is_multiple_of(4) {
                        for sy in (0..8).step_by(4) {
                            for sx in (0..8).step_by(4) {
                                emit_leaf(&mut records, bx + sx, by + sy, 2, &mut z_val, sx + sy);
                            }
                        }
                    } else {
                        for sy in 0..4 {
                            for sx in 0..4 {
                                emit_leaf(&mut records, bx + sx, by + sy, 0, &mut z_val, sx + sy);
                            }
                        }
                    }
                }
                2 => {
                    if bx.is_multiple_of(2) && by.is_multiple_of(2) {
                        for sy in (0..6).step_by(2) {
                            for sx in (0..6).step_by(2) {
                                emit_leaf(&mut records, bx + sx, by + sy, 1, &mut z_val, sx + sy);
                            }
                        }
                    } else {
                        for sy in 0..4 {
                            for sx in 0..4 {
                                emit_leaf(&mut records, bx + sx, by + sy, 0, &mut z_val, sx + sy);
                            }
                        }
                    }
                }
                _ => {
                    let limit = if include_large_cloud { 8 } else { 4 };
                    for sy in 0..limit {
                        for sx in 0..limit {
                            emit_leaf(&mut records, bx + sx, by + sy, 0, &mut z_val, sx * 3 + sy);
                            if (sx + sy) % 3 == 0 {
                                let x = bx + sx;
                                let y = by + sy;
                                records.push(Point {
                                    x: (x * 16 + 8) as u16,
                                    y: (y * 16 + 8) as u16,
                                    z: z_val,
                                    dx: 129,
                                    dy: 127,
                                    major: 12,
                                    minor: 10,
                                    angle: 0,
                                    thickness: 16,
                                    r: 40u8.wrapping_add(((x ^ y) & 31) as u8),
                                    g: 42u8.wrapping_add(((x + y) & 31) as u8),
                                    b: 44u8.wrapping_add(((x * 3 + y) & 31) as u8),
                                    a: 240,
                                });
                                z_val = z_val.saturating_sub(1);
                            }
                        }
                    }
                }
            }
        }
    }

    let len = records.len();
    if len > 20 {
        records[len - 5].z = records[len - 6].z.saturating_add(500);
        records.swap(2, 3);
    }

    let mut raw = vec![0u8; records.len() * 16];
    for (i, p) in records.iter().enumerate() {
        p.write_le_bytes((&mut raw[i * 16..i * 16 + 16]).try_into().unwrap());
    }
    raw
}

/// CPU reference implementation of the GPU reconstruction pass on `ComputeSite` + `ComputePatch`.
fn reconstruct_from_compute(
    sites: &[ComputeSite],
    anchor_surfaces: &[u32],
    patches: &[ComputePatch],
    device_depth: bool,
) -> (Vec<u8>, Vec<u32>) {
    let n = sites.len();
    let mut surfaces = vec![0u32; n];
    if device_depth {
        for i in 0..n {
            let s = sites[i];
            let link = s.link & 0x00ff_ffff;
            let j = if link != 0 { link as usize } else { i };
            let (from, at) = if j != 0 {
                (surfaces[j - 1], sites[j - 1].xy)
            } else {
                (0u32, 0u32)
            };
            let dot = ((s.xy & 65535) as i32 - (at & 65535) as i32)
                * (((from >> 16) & 255) as i32 - 128)
                + ((s.xy >> 16) as i32 - (at >> 16) as i32) * ((from >> 24) as i32 - 128);
            let dz = (s.surface & 65535) as u16;
            let unzig = (dz >> 1) ^ 0u16.wrapping_sub(dz & 1);
            let z = (from as u16)
                .wrapping_add((dot * 3 / 50) as u16)
                .wrapping_add(unzig);
            let slope = if s.reference != 0 {
                anchor_surfaces[(s.reference - 1) as usize]
            } else {
                from
            };
            let dx = ((s.surface >> 16) as u8).wrapping_add((slope >> 16) as u8);
            let dy = ((s.surface >> 24) as u8).wrapping_add((slope >> 24) as u8);
            surfaces[i] = u32::from(z) | (u32::from(dx) << 16) | (u32::from(dy) << 24);
        }
    } else {
        for i in 0..n {
            surfaces[i] = sites[i].surface;
        }
    }

    let bucket = |i: usize| -> usize {
        let group = (sites[i].shape & 255) as usize;
        let z = (surfaces[i] & 65535) as usize;
        (group << 16) + (65535 - z)
    };
    let max_b = (0..n).map(bucket).max().unwrap_or(0);
    let mut start = vec![0usize; max_b + 1];
    for i in 0..n {
        start[bucket(i)] += 1;
    }
    let mut base = 0usize;
    for slot in &mut start {
        let c = *slot;
        *slot = base;
        base += c;
    }

    let pack_point = |i: usize| -> Point {
        let s = sites[i];
        let surf = surfaces[i];
        let g = (s.pigment >> 8) as u8;
        let r = (s.pigment as u8).wrapping_add(g);
        let b = ((s.pigment >> 16) as u8).wrapping_add(g);
        Point {
            x: (s.xy & 65535) as u16,
            y: (s.xy >> 16) as u16,
            z: (surf & 65535) as u16,
            dx: (surf >> 16) as u8,
            dy: (surf >> 24) as u8,
            major: (s.shape >> 8) as u8,
            minor: (s.shape >> 16) as u8,
            angle: (s.pigment >> 24) as u8,
            thickness: (s.shape >> 24) as u8,
            r,
            g,
            b,
            a: (s.link >> 24) as u8,
        }
    };

    let mut out = vec![0u8; n * 16];
    for i in 0..n {
        let b = bucket(i);
        let at = start[b];
        start[b] += 1;
        pack_point(i).write_le_bytes((&mut out[at * 16..at * 16 + 16]).try_into().unwrap());
    }
    for patch in patches {
        let to = patch.to as usize;
        let from = patch.from as usize;
        pack_point(from).write_le_bytes((&mut out[to * 16..to * 16 + 16]).try_into().unwrap());
    }
    (out, surfaces)
}

#[test]
fn wsp2_ordered_32b_word_trial_and_random_seek() {
    let n_records = 128usize;
    let mut frames = Vec::new();
    for f in 0..6u32 {
        let mut buf = Vec::with_capacity(n_records * 32);
        for i in 0..n_records {
            let x = (i as f32) * 0.25 + (f as f32) * 0.1;
            let y = ((i % 16) as f32) * 0.5 - (f as f32) * 0.05;
            let z = 10.0f32 + (i as f32) * 0.01;
            let sx = 0.02f32;
            let sy = 0.03f32;
            let sz = 0.04f32;
            for val in [x, y, z, sx, sy, sz] {
                buf.extend_from_slice(&val.to_bits().to_le_bytes());
            }
            buf.extend_from_slice(&[
                (i & 255) as u8,
                (f * 13) as u8,
                128,
                255,
                10,
                20,
                30,
                40,
            ]);
        }
        frames.push(Drawing {
            timing: Timing {
                frame: f * 2,
                hold: 2,
                lens: [1.0, 0.5, 0.25, 0.0],
            },
            records: buf,
            cut: f == 3,
        });
    }

    let opts = Options {
        stride: 32,
        group: 4,
        level: 6,
        ..Options::default()
    };
    let mut stream = Vec::new();
    let mut z = ZstdCodec::new().unwrap();
    let stats = encode_with(
        &mut stream,
        &opts,
        frames.len() as u32,
        |i| Ok(frames[i as usize].clone()),
        &mut z,
    )
    .unwrap();
    assert_eq!(stats.records, (n_records * frames.len()) as u64);

    let mut dec_zstd = Decoder::from_slice_zstd(&stream).unwrap();
    assert_eq!(dec_zstd.version(), 2);
    assert_eq!(dec_zstd.find(5).unwrap(), 2);

    #[cfg(feature = "ruzstd")]
    let mut dec_ru = Decoder::from_slice_ruzstd(&stream).unwrap();
    #[cfg(feature = "ruzstd")]
    {
        assert_eq!(dec_ru.version(), 2);
        assert_eq!(dec_ru.find(7).unwrap(), 3);
    }

    for idx in [5, 0, 3, 2, 4, 1] {
        assert_eq!(dec_zstd.decode(idx).unwrap(), frames[idx].records.as_slice());
        #[cfg(feature = "ruzstd")]
        assert_eq!(dec_ru.decode(idx).unwrap(), frames[idx].records.as_slice());
    }
}

#[test]
fn wsp2_spatial_and_motion_roundtrip() {
    let opts = Options {
        stride: 16,
        width: 128,
        height: 128,
        group: 4,
        level: 6,
        motion: true,
        lattice: false,
        ..Options::default()
    };
    let frames: Vec<Drawing> = (0..5u32)
        .map(|f| Drawing {
            timing: Timing {
                frame: f,
                hold: 1,
                lens: [0.0; 4],
            },
            records: make_registered_frame(128, 128, (f as i32) * 2, f as i32, f, false),
            cut: false,
        })
        .collect();

    let mut stream = Vec::new();
    let mut z = ZstdCodec::new().unwrap();
    let stats = encode_with(
        &mut stream,
        &opts,
        frames.len() as u32,
        |i| Ok(frames[i as usize].clone()),
        &mut z,
    )
    .unwrap();
    assert_eq!(stats.spatial, frames.len() as u32);

    let mut dec_z = Decoder::from_slice_zstd(&stream).unwrap();
    assert_eq!(dec_z.version(), 2);
    #[cfg(feature = "ruzstd")]
    let mut dec_r = Decoder::from_slice_ruzstd(&stream).unwrap();

    for (i, fr) in frames.iter().enumerate() {
        assert_eq!(dec_z.decode(i).unwrap(), fr.records.as_slice());
        #[cfg(feature = "ruzstd")]
        assert_eq!(dec_r.decode(i).unwrap(), fr.records.as_slice());
    }
}

#[test]
fn full_wsp3_to_wsp6_pipeline_and_compute_parity() {
    let opts = Options {
        stride: 16,
        width: 256,
        height: 256,
        group: 4,
        level: 6,
        motion: true,
        lattice: true,
        plan: true,
        ..Options::default()
    };
    let frames: Vec<Drawing> = (0..6u32)
        .map(|f| Drawing {
            timing: Timing {
                frame: f * 3,
                hold: 3,
                lens: [35.0, 0.0, 0.0, 1.0],
            },
            records: make_registered_frame(256, 256, (f as i32) * 2, (f as i32) - 1, f, true),
            cut: false,
        })
        .collect();
    assert!(frames[0].records.len() / 16 >= 1000);

    // Stage 1: WSP3
    let mut wsp3_1t = Vec::new();
    let mut z = ZstdCodec::new().unwrap();
    encode_with(
        &mut wsp3_1t,
        &opts,
        frames.len() as u32,
        |i| Ok(frames[i as usize].clone()),
        &mut z,
    )
    .unwrap();

    #[cfg(feature = "rayon")]
    {
        let mut wsp3_par = Vec::new();
        parallel::encode_parallel(&mut wsp3_par, &opts, frames.len() as u32, |i| {
            Ok(frames[i as usize].clone())
        })
        .unwrap();
        assert_eq!(wsp3_1t, wsp3_par, "WSP3 1T vs parallel mismatch");
    }

    // Stage 2: WSP4
    let track_opt = TrackOptions {
        level: 6,
        tight: false,
        cuts: Vec::new(),
    };
    let mut observed_frames = 0usize;
    let mut wsp4_1t = Vec::new();
    let t_stats = track_with(
        &mut wsp4_1t,
        wsp3_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &track_opt,
        Some(|_tick: u32, pts: &[sub_windsplat_core::TrackPoint]| {
            assert!(!pts.is_empty());
            observed_frames += 1;
        }),
    )
    .unwrap();
    assert_eq!(observed_frames, frames.len());
    assert!(t_stats.links > 0);

    #[cfg(feature = "rayon")]
    {
        let mut wsp4_par = Vec::new();
        parallel::track_parallel(
            &mut wsp4_par,
            wsp3_1t.as_slice(),
            ZstdCodec::new().unwrap(),
            &track_opt,
            None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
        )
        .unwrap();
        assert_eq!(wsp4_1t, wsp4_par, "WSP4 1T vs parallel mismatch");
    }

    // Stage 3: WSP5
    let tree_opt = TreeOptions {
        level: 6,
        tight: false,
    };
    let mut wsp5_1t = Vec::new();
    let tr_stats = tree_with(
        &mut wsp5_1t,
        wsp4_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &tree_opt,
    )
    .unwrap();
    assert!(tr_stats.trees > 0);

    #[cfg(feature = "rayon")]
    {
        let mut wsp5_par = Vec::new();
        parallel::tree_parallel(
            &mut wsp5_par,
            wsp4_1t.as_slice(),
            ZstdCodec::new().unwrap(),
            &tree_opt,
        )
        .unwrap();
        assert_eq!(wsp5_1t, wsp5_par, "WSP5 1T vs parallel mismatch");
    }

    // Stage 4: WSP6
    let mut wsp6_1t = Vec::new();
    let f_stats = accelerate_with(
        &mut wsp6_1t,
        wsp5_1t.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &tree_opt,
    )
    .unwrap();
    assert!(f_stats.accelerated > 0);

    #[cfg(feature = "rayon")]
    {
        let mut wsp6_par = Vec::new();
        parallel::accelerate_parallel(
            &mut wsp6_par,
            wsp5_1t.as_slice(),
            ZstdCodec::new().unwrap(),
            &tree_opt,
        )
        .unwrap();
        assert_eq!(wsp6_1t, wsp6_par, "WSP6 1T vs parallel mismatch");
    }

    // Verify WSP3..WSP6 decode identically across enabled backends
    for (ver, data) in [(3, &wsp3_1t), (4, &wsp4_1t), (5, &wsp5_1t), (6, &wsp6_1t)] {
        let mut dz = Decoder::from_slice_zstd(data).unwrap();
        assert_eq!(dz.version(), ver);
        #[cfg(feature = "ruzstd")]
        let mut dr = Decoder::from_slice_ruzstd(data).unwrap();
        #[cfg(feature = "ruzstd")]
        assert_eq!(dr.version(), ver);

        for (i, fr) in frames.iter().enumerate() {
            assert_eq!(dz.decode(i).unwrap(), fr.records.as_slice());
            #[cfg(feature = "ruzstd")]
            assert_eq!(dr.decode(i).unwrap(), fr.records.as_slice());
            let guide = dz.inspect(i).unwrap();
            assert_eq!(guide.len(), (fr.records.len() / 16) * 4);
        }
    }

    // Verify ComputeInput (WSP6 GPU feeder) in BOTH host-depth and device-depth modes + undersized anchor check
    for device_depth in [false, true] {
        #[cfg(feature = "ruzstd")]
        let mut ci = ComputeInput::new(wsp6_1t.as_slice(), RuzstdDecoder::new()).unwrap();
        #[cfg(not(feature = "ruzstd"))]
        let mut ci = ComputeInput::new(wsp6_1t.as_slice(), ZstdCodec::new().unwrap()).unwrap();

        let max_count = ci.index().iter().map(|e| e.count as usize).max().unwrap();
        let mut anchor_sites = vec![ComputeSite::default(); max_count];
        let mut anchor_surfaces = vec![0u32; max_count];
        let mut working_sites = vec![ComputeSite::default(); max_count];
        let mut edits = vec![ComputePatch::default(); max_count / 2 + 16];

        for (i, fr) in frames.iter().enumerate() {
            let is_key = ci.index()[i].key as usize == i;
            if !is_key {
                // Undersized anchor slice must return Err, never panic!
                let tiny_anchor = [ComputeSite::default(); 1];
                assert!(ci
                    .prepare(
                        i,
                        &mut working_sites,
                        Some(&tiny_anchor),
                        &mut edits,
                        device_depth,
                        || {}
                    )
                    .is_err());
            }
            let cf = if is_key {
                ci.prepare(i, &mut anchor_sites, None, &mut edits, device_depth, || {})
                    .unwrap()
            } else {
                ci.prepare(
                    i,
                    &mut working_sites,
                    Some(&anchor_sites),
                    &mut edits,
                    device_depth,
                    || {},
                )
                .unwrap()
            };
            let sites_slice = if is_key {
                &anchor_sites[..cf.count as usize]
            } else {
                &working_sites[..cf.count as usize]
            };
            let (rebuilt, surfaces) = reconstruct_from_compute(
                sites_slice,
                &anchor_surfaces,
                &edits[..cf.patches as usize],
                device_depth,
            );
            if is_key {
                anchor_surfaces[..surfaces.len()].copy_from_slice(&surfaces);
            }
            assert_eq!(
                rebuilt, fr.records,
                "ComputeInput mismatch at frame {i} (device_depth={device_depth})"
            );
        }
    }
}

#[test]
fn rejects_corrupt_streams_oob_key_overflow_and_sink_reuse() {
    let opts = Options {
        stride: 32,
        group: 4,
        level: 3,
        ..Options::default()
    };
    let d0 = Drawing {
        timing: Timing {
            frame: 0,
            hold: 1,
            lens: [0.0; 4],
        },
        records: vec![42u8; 32 * 40],
        cut: false,
    };
    let d1 = Drawing {
        timing: Timing {
            frame: 1,
            hold: 1,
            lens: [0.0; 4],
        },
        records: vec![43u8; 32 * 40],
        cut: false,
    };
    let mut stream = Vec::new();
    let mut z = ZstdCodec::new().unwrap();
    encode_with(
        &mut stream,
        &opts,
        2,
        |i| Ok(if i == 0 { d0.clone() } else { d1.clone() }),
        &mut z,
    )
    .unwrap();

    // 1. Reusing a non-empty Vec<u8> or non-empty WriteSeekSink must be rejected
    assert!(encode_with(&mut stream, &opts, 1, |_| Ok(d0.clone()), &mut z).is_err());
    let mut non_empty_cursor = WriteSeekSink(std::io::Cursor::new(vec![1u8, 2, 3]));
    assert!(encode_with(&mut non_empty_cursor, &opts, 1, |_| Ok(d0.clone()), &mut z).is_err());

    // 2. Crafted OOB e.key on entry 1 (with recomputed valid directory CRC) must return Err, not panic!
    for bad_key in [2u32, u32::MAX] {
        let mut crafted = stream.clone();
        // Entry 1 starts at 40 + 64 = 104; `key` is at +12 -> offset 116.
        crafted[116..120].copy_from_slice(&bad_key.to_le_bytes());
        // Recompute directory CRC over header + 2 entries (40 + 128 = 168 bytes) with bytes 36..40 zeroed.
        crafted[36..40].copy_from_slice(&0u32.to_le_bytes());
        let dir_crc = checksum(&crafted[..168]);
        crafted[36..40].copy_from_slice(&dir_crc.to_le_bytes());
        assert!(Decoder::from_slice_zstd(&crafted).is_err());
        #[cfg(feature = "ruzstd")]
        assert!(Decoder::from_slice_ruzstd(&crafted).is_err());
    }

    // 3. Crafted overflowing `color_bytes = u32::MAX` in packed lattice read_planes must return Err
    {
        let grid = Grid::new(&Options {
            stride: 16,
            width: 64,
            height: 64,
            lattice: true,
            ..Options::default()
        });
        let mut bad_raw = Vec::new();
        bad_raw.extend_from_slice(&1u32.to_le_bytes()); // split = 1
        bad_raw.extend_from_slice(&u32::MAX.to_le_bytes()); // color_bytes = u32::MAX
        for _ in 0..5 {
            bad_raw.extend_from_slice(&0u32.to_le_bytes()); // empty shape tables
        }
        let mut cached_tree = None;
        let mut work = lattice::Workspace::default();
        assert!(lattice::read_planes(
            &bad_raw,
            1,
            grid,
            None,
            true,
            1, // packed = true
            &mut cached_tree,
            &mut work,
            false,
            None,
        )
        .is_err());
    }

    // 4. Corrupt magic, directory CRC, packet CRC, out-of-bounds tick
    let mut bad_magic = stream.clone();
    bad_magic[3] = b'9';
    assert!(Decoder::from_slice_zstd(&bad_magic).is_err());

    let mut bad_dir_crc = stream.clone();
    bad_dir_crc[36] ^= 1;
    assert!(Decoder::from_slice_zstd(&bad_dir_crc).is_err());

    let mut bad_pkt = stream.clone();
    let last = bad_pkt.len() - 1;
    bad_pkt[last] ^= 0xff;
    let mut dec = Decoder::from_slice_zstd(&bad_pkt).unwrap();
    assert!(dec.decode(1).is_err());

    let dec_ok = Decoder::from_slice_zstd(&stream).unwrap();
    assert!(dec_ok.find(2).is_err());

    // 5. Trailing garbage and skippable Zstd frames rejected consistently across zstd & ruzstd
    let mut z_frame = z.compress(&[1u8, 2, 3, 4], 3).unwrap();
    z_frame.push(0x00);
    let mut out = [0u8; 4];
    assert!(z.decompress_exact(&z_frame, &mut out).is_err());
    #[cfg(feature = "ruzstd")]
    {
        let mut ru = RuzstdDecoder::new();
        assert!(ru.decompress_exact(&z_frame, &mut out).is_err());
    }
    let skippable = [0x50u8, 0x2A, 0x4D, 0x18, 0x00, 0x00, 0x00, 0x00];
    let mut empty_out = [];
    assert!(z.decompress_exact(&skippable, &mut empty_out).is_err());
    #[cfg(feature = "ruzstd")]
    {
        let mut ru = RuzstdDecoder::new();
        assert!(ru.decompress_exact(&skippable, &mut empty_out).is_err());
    }

    // 6. Direct low-level helper bounds & reuse guards
    let mut tmp_out = Vec::new();
    assert!(ordered::undo_ordered(&[0u8; 4], &[], &mut tmp_out, 32).is_err());
    let grid = Grid::new(&opts);
    let mut pose = Pose::default();
    assert!(spatial::undo_spatial(&[0u8; 2], 1, grid, &Vec::new(), &mut pose).is_err());
    let mut tiny_rgb = [0u8; 2];
    assert!(rans::paint::decode(&[0u8; 4], &mut tiny_rgb, 4).is_err());
    assert!(rans::context::decode::<false>(&[0u8; 4], &mut tiny_rgb, 4, 2, None).is_err());
    let mut book = lattice::ShapeBook::default();
    assert!(book.build(&[], grid));
    assert!(book.build(&[], grid));
}
