use sub_windsplat_core::{
    accelerate_with, encode_with, track_with, tree_with, ComputeFrame, ComputeInput, ComputePatch,
    ComputeSite, Decoder, Drawing, Options, Point, RuzstdDecoder, Timing, TrackOptions,
    TreeOptions, ZstdCodec,
};
use sub_windsplat_wgpu::{ComputeFrameRef, WgpuReconstructor};

fn request_headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ..Default::default()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
    }))?;
    let info = adapter.get_info();
    eprintln!(
        "Using headless wgpu adapter: {} ({:?}, {:?})",
        info.name, info.device_type, info.backend
    );
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("subwsp-headless-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .ok()?;
    Some((device, queue))
}

fn make_registered_frame(w: u32, h: u32, shift_x: i32, shift_y: i32, seed: u32) -> Vec<u8> {
    let mut records = Vec::new();
    // Keep colors/shapes mostly coherent across frames in a GOP (varying gently with `seed`)
    // while shifting spatially by `(shift_x, shift_y)` so WSP6 emits true motion-compensated
    // delta frames with `reference != 0` slope resets and `link != 0` ink links!
    for y in (4..h.saturating_sub(4)).step_by(2) {
        for x in (4..w.saturating_sub(4)).step_by(2) {
            let gx = (x as i32 + shift_x).clamp(0, w as i32 - 1) as u32;
            let gy = (y as i32 + shift_y).clamp(0, h as i32 - 1) as u32;
            let z = (58_000u32.saturating_sub(y * 300 + x * 9 + seed * 3)) as u16;
            records.push(Point {
                x: (gx * 16 + 8) as u16,
                y: (gy * 16 + 8) as u16,
                z,
                dx: 128u8.wrapping_add(((x * 3) % 19) as u8).wrapping_sub(9),
                dy: 128u8.wrapping_add(((y * 5) % 17) as u8).wrapping_sub(8),
                major: 16,
                minor: 10,
                angle: ((x * 7 + y * 11) & 0xff) as u8,
                thickness: 6,
                r: ((x * 5 + 31) & 0xff) as u8,
                g: ((y * 7 + 19) & 0xff) as u8,
                b: (((x ^ y) * 9 + 11) & 0xff) as u8,
                a: 255,
            });
            // Add ink splat (major == 12) on every 3rd cell to exercise base->ink link resets!
            if (x + y) % 6 == 0 {
                records.push(Point {
                    x: (gx * 16 + 8) as u16,
                    y: (gy * 16 + 8) as u16,
                    z: z.saturating_sub(2),
                    dx: 128u8.wrapping_add((x % 9) as u8).wrapping_sub(4),
                    dy: 128u8.wrapping_add((y % 9) as u8).wrapping_sub(4),
                    major: 12,
                    minor: 6,
                    angle: 0,
                    thickness: 4,
                    r: ((x * 13 + 7) & 0xff) as u8,
                    g: ((y * 15 + 5) & 0xff) as u8,
                    b: ((x + y + 3) & 0xff) as u8,
                    a: 220,
                });
            }
        }
    }

    // Sort descending by z (single depth group) and inject deterministic tie-break swaps
    // so WSP6 emits real ComputePatch entries.
    records.sort_by_key(|a| std::cmp::Reverse(a.z));
    if records.len() > 12 {
        records[5].z = records[4].z;
        records.swap(4, 5);
        records[9].z = records[8].z;
        records.swap(8, 9);
    }

    let mut raw = vec![0u8; records.len() * 16];
    for (i, p) in records.iter().enumerate() {
        p.write_le_bytes((&mut raw[i * 16..i * 16 + 16]).try_into().unwrap());
    }
    raw
}

fn build_wsp6(frames: &[Drawing], width: u32, height: u32) -> Vec<u8> {
    let opts = Options {
        stride: 16,
        width,
        height,
        group: 4,
        level: 3,
        motion: true,
        lattice: true,
        ..Options::default()
    };
    let mut z = ZstdCodec::new().unwrap();
    let mut wsp3 = Vec::new();
    encode_with(
        &mut wsp3,
        &opts,
        frames.len() as u32,
        |i| Ok(frames[i as usize].clone()),
        &mut z,
    )
    .unwrap();
    let mut wsp4 = Vec::new();
    track_with(
        &mut wsp4,
        wsp3.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &TrackOptions {
            level: 3,
            tight: false,
            cuts: Vec::new(),
        },
        None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
    )
    .unwrap();
    let mut wsp5 = Vec::new();
    tree_with(
        &mut wsp5,
        wsp4.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &TreeOptions {
            level: 3,
            tight: false,
        },
    )
    .unwrap();
    let mut wsp6 = Vec::new();
    accelerate_with(
        &mut wsp6,
        wsp5.as_slice(),
        ZstdCodec::new().unwrap(),
        &mut z,
        &TreeOptions {
            level: 3,
            tight: false,
        },
    )
    .unwrap();
    wsp6
}

#[test]
fn gpu_wsp6_bit_exact_parity_against_cpu_decoder() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU parity test.");
        return;
    };

    // 5 frames (key + 3 deltas + next key) with >1000 splats/frame (multi-workgroup scan & sort).
    let frames: Vec<Drawing> = (0..5u32)
        .map(|i| Drawing {
            timing: Timing {
                frame: i * 2,
                hold: 2,
                lens: [24.0, 0.0, 0.0, 1.0],
            },
            records: make_registered_frame(128, 128, (i % 3) as i32, (i % 2) as i32, i),
            cut: false,
        })
        .collect();
    let wsp6 = build_wsp6(&frames, 128, 128);

    let mut cpu_dec = Decoder::from_slice_ruzstd(&wsp6).unwrap();
    let mut gpu = WgpuReconstructor::new(&device);

    for device_depth in [false, true] {
        let mut ci = ComputeInput::new(wsp6.as_slice(), RuzstdDecoder::new()).unwrap();
        let max_count = ci.index().iter().map(|e| e.count as usize).max().unwrap();
        let mut anchor_sites = vec![ComputeSite::default(); max_count];
        let mut working_sites = vec![ComputeSite::default(); max_count];
        let mut edits = vec![ComputePatch::default(); max_count / 2 + 16];

        let mut saw_delta = false;
        let mut saw_patches = false;
        let mut saw_ink = false;
        let mut saw_reference = false;
        let mut saw_link = false;

        for i in 0..frames.len() {
            let is_key = ci.index()[i].key as usize == i;
            let cf = if is_key {
                ci.prepare(i, &mut anchor_sites, None, &mut edits, device_depth, || {})
                    .unwrap()
            } else {
                saw_delta = true;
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
            saw_patches |= cf.patches > 0;
            saw_ink |= cf.split < cf.count;

            let sites_slice = if is_key {
                &anchor_sites[..cf.count as usize]
            } else {
                &working_sites[..cf.count as usize]
            };
            saw_reference |= sites_slice.iter().any(|s| s.reference != 0);
            saw_link |= sites_slice.iter().any(|s| (s.link & 0x00ff_ffff) != 0);
            let gpu_bytes = gpu
                .reconstruct_to_vec(
                    &device,
                    &queue,
                    &ComputeFrameRef {
                        sites: sites_slice,
                        patches: &edits[..cf.patches as usize],
                        frame: cf,
                        device_depth,
                    },
                )
                .unwrap();
            let cpu_bytes = cpu_dec.decode(i).unwrap();
            assert_eq!(
                gpu_bytes, cpu_bytes,
                "GPU vs CPU byte mismatch on frame {i} (device_depth={device_depth}, count={}, split={}, patches={})",
                cf.count, cf.split, cf.patches
            );
        }

        assert!(saw_delta, "expected at least one delta frame");
        assert!(saw_patches, "expected at least one frame with tie-break patches");
        assert!(saw_ink, "expected base + ink split");
        assert!(saw_reference, "expected temporal reference != 0 slope resets");
        assert!(saw_link, "expected base->ink link != 0 resets");
    }
}

#[test]
fn gpu_handles_empty_single_duplicate_patches_and_multilevel_scan() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live GPU edge-case test.");
        return;
    };
    let mut gpu = WgpuReconstructor::new(&device);

    // 1. Empty frame (count == 0).
    let empty = gpu
        .reconstruct_to_vec(
            &device,
            &queue,
            &ComputeFrameRef {
                sites: &[],
                patches: &[],
                frame: ComputeFrame {
                    count: 0,
                    split: 0,
                    patches: 0,
                    key: true,
                },
                device_depth: true,
            },
        )
        .unwrap();
    assert!(empty.is_empty());

    // 2. Duplicate patches targeting the same `to` index -> last patch MUST win!
    let sites = vec![
        ComputeSite {
            xy: (16u32) | (32u32 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 10 | (20 << 8) | (30 << 16) | (40 << 24),
            surface: 1000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        },
        ComputeSite {
            xy: (48u32) | (64u32 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 50 | (60 << 8) | (70 << 16) | (80 << 24),
            surface: 2000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        },
        ComputeSite {
            xy: (80u32) | (96u32 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 90 | (100 << 8) | (110 << 16) | (120 << 24),
            surface: 3000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        },
    ];
    let patches = vec![
        ComputePatch { to: 0, from: 0 },
        ComputePatch { to: 0, from: 1 },
        ComputePatch { to: 0, from: 2 }, // LAST patch must win at slot 0!
    ];
    let out = gpu
        .reconstruct_to_vec(
            &device,
            &queue,
            &ComputeFrameRef {
                sites: &sites,
                patches: &patches,
                frame: ComputeFrame {
                    count: 3,
                    split: 3,
                    patches: 3,
                    key: true,
                },
                device_depth: false,
            },
        )
        .unwrap();
    let p0 = Point::from_le_bytes(out[0..16].try_into().unwrap());
    assert_eq!(p0.x, 80);
    assert_eq!(p0.y, 96);
    assert_eq!(p0.z, 3000);

    // 3. Full 3-level hierarchical scan (> 65,536 tile_hists elements -> 135,000 sites!)
    // Stage 1: 528 blocks (> 256) exercises 2-level site scan.
    // Stage 2: 128 * 528 = 67,584 tile_hists (> 65,536 -> b1 = 264 > 256, b2 = 2)
    // exercises all 3 levels (lvl0 -> lvl1 -> lvl2 -> lvl3) of `encode_array_scan`.
    let n = 135_000usize;
    let mut big_sites = Vec::with_capacity(n);
    let mut expected_surfaces = Vec::with_capacity(n);
    let mut prev_surf = 0u32;
    let mut prev_xy = 0u32;
    for i in 0..n {
        let xy = (((i as u32 % 512) * 16 + 8) & 0xffff) | ((((i as u32 / 512) * 16 + 8) & 0xffff) << 16);
        let dz = ((i * 13) & 0x3f) as u16;
        let dx_raw = ((i % 5) as u8).wrapping_sub(2);
        let dy_raw = ((i % 3) as u8).wrapping_sub(1);
        let group = (i % 8) as u32;
        big_sites.push(ComputeSite {
            xy,
            shape: group | (16 << 8) | (10 << 16) | (4 << 24),
            pigment: ((i & 0xff) as u32) | (((i >> 3) & 0xff) as u32) << 8,
            surface: u32::from(dz) | (u32::from(dx_raw) << 16) | (u32::from(dy_raw) << 24),
            link: 255 << 24,
            reference: 0,
        });

        let dot = ((xy & 65535) as i32 - (prev_xy & 65535) as i32)
            * (((prev_surf >> 16) & 255) as i32 - 128)
            + ((xy >> 16) as i32 - (prev_xy >> 16) as i32) * ((prev_surf >> 24) as i32 - 128);
        let unzig = (dz >> 1) ^ 0u16.wrapping_sub(dz & 1);
        let z = (prev_surf as u16)
            .wrapping_add((dot * 3 / 50) as u16)
            .wrapping_add(unzig);
        let dx = dx_raw.wrapping_add((prev_surf >> 16) as u8);
        let dy = dy_raw.wrapping_add((prev_surf >> 24) as u8);
        prev_surf = u32::from(z) | (u32::from(dx) << 16) | (u32::from(dy) << 24);
        prev_xy = xy;
        expected_surfaces.push(prev_surf);
    }

    let gpu_big = gpu
        .reconstruct_to_vec(
            &device,
            &queue,
            &ComputeFrameRef {
                sites: &big_sites,
                patches: &[],
                frame: ComputeFrame {
                    count: n as u32,
                    split: n as u32,
                    patches: 0,
                    key: true,
                },
                device_depth: true,
            },
        )
        .unwrap();

    // CPU reference sort + pack for the 70,000-site multi-level scan frame.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| {
        let group = big_sites[i].shape & 255;
        let z = expected_surfaces[i] & 0xffff;
        (group << 16) | (0xffff - z)
    });
    let mut cpu_big = vec![0u8; n * 16];
    for (out_pos, &i) in order.iter().enumerate() {
        let s = big_sites[i];
        let surf = expected_surfaces[i];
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
        .write_le_bytes((&mut cpu_big[out_pos * 16..out_pos * 16 + 16]).try_into().unwrap());
    }
    assert_eq!(gpu_big, cpu_big, "70k-site multi-level GPU scan/sort mismatch");
}
