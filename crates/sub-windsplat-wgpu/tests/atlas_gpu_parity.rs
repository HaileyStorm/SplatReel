use sub_windsplat_core::atlas::{
    decode_atlas_planes, decode_atlas_raw_planes, encode_atlas, generate_synthetic_canopy_asset,
    quaternion_dot_abs, quaternion_to_rotation_matrix, rotation_matrix_det, AtlasHeader,
    AtlasOptions, AtlasPredictor, Gaussian3D, GpuPackedSplat, PlaneCodec,
};
use sub_windsplat_wgpu::{AtlasReconstructor, RenderGaussian};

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
        "Using headless wgpu adapter for AtlasLC parity: {} ({:?}, {:?})",
        info.name, info.device_type, info.backend
    );
    pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("subwsp-atlas-headless-test"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::Performance,
        },
        None,
    ))
    .ok()
}

fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    [q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm]
}

/// Three asymmetric Gaussians positioned along `+X`, `+Y`, and `+Z` in the right-handed
/// metric object frame, each with distinct anisotropic scales and distinct 3D rotations.
fn asymmetric_landmarks() -> [Gaussian3D; 3] {
    [
        // +X landmark: 45 deg about Z
        Gaussian3D {
            pos: [2.25, 0.10, -0.05],
            scale: [-1.2, -3.4, -2.1],
            rot: normalize_quat([0.9238795, 0.0, 0.0, 0.3826834]),
            opacity: 2.4,
            sh_dc: [0.85, -0.20, 0.15],
            sh_rest: None,
        },
        // +Y landmark: 60 deg about X
        Gaussian3D {
            pos: [-0.15, 2.60, 0.20],
            scale: [-3.1, -1.0, -2.6],
            rot: normalize_quat([0.8660254, 0.5, 0.0, 0.0]),
            opacity: 1.9,
            sh_dc: [-0.30, 0.90, 0.05],
            sh_rest: None,
        },
        // +Z landmark: compound asymmetric rotation (non-axis-aligned)
        Gaussian3D {
            pos: [0.08, -0.22, 3.10],
            scale: [-2.8, -2.0, -0.9],
            rot: normalize_quat([0.65, 0.35, -0.55, 0.3905125]),
            opacity: 2.8,
            sh_dc: [0.10, 0.25, 0.92],
            sh_rest: None,
        },
    ]
}

fn verify_landmarks_unpacked(
    header: &AtlasHeader,
    packed_splats: &[GpuPackedSplat],
    expected_landmarks: &[Gaussian3D; 3],
) {
    let extent = header.extent_xyz_m();
    let max_pos_tol = extent[0].max(extent[1]).max(extent[2]) / 65_534.0 + 1e-4;

    let unpacked: Vec<Gaussian3D> = packed_splats.iter().map(|s| s.unpack(header)).collect();

    for (idx, expected) in expected_landmarks.iter().enumerate() {
        // Spherical sorting permutes splat order; locate the unique closest reconstructed landmark.
        let best = unpacked
            .iter()
            .min_by(|a, b| {
                let da = (a.pos[0] - expected.pos[0]).powi(2)
                    + (a.pos[1] - expected.pos[1]).powi(2)
                    + (a.pos[2] - expected.pos[2]).powi(2);
                let db = (b.pos[0] - expected.pos[0]).powi(2)
                    + (b.pos[1] - expected.pos[1]).powi(2)
                    + (b.pos[2] - expected.pos[2]).powi(2);
                da.total_cmp(&db)
            })
            .expect("non-empty unpacked splats");

        for axis in 0..3 {
            let err = (best.pos[axis] - expected.pos[axis]).abs();
            assert!(
                err <= max_pos_tol,
                "landmark {idx} axis {axis} position error {err} exceeds {max_pos_tol}"
            );
        }

        // Verify right-handed rotation matrix determinant det(R) = +1 and quaternion agreement.
        // `GpuPackedSplat` stores 7-bit smallest-three components (~0.8 deg quantization).
        let qdot = quaternion_dot_abs(best.rot, expected.rot);
        assert!(
            qdot >= 0.998,
            "landmark {idx} GPU-unpacked quaternion dot {qdot} below 0.998"
        );
        let r_hat = quaternion_to_rotation_matrix(best.rot);
        let det = rotation_matrix_det(&r_hat);
        assert!(
            (det - 1.0).abs() <= 1e-4,
            "landmark {idx} rotation matrix handedness det(R) = {det} (expected +1.0)"
        );

        // Verify principal axis direction (first column of R = R * e_x) matches within tolerance.
        let r_exp = quaternion_to_rotation_matrix(expected.rot);
        let axis_dot = r_hat[0][0] * r_exp[0][0]
            + r_hat[1][0] * r_exp[1][0]
            + r_hat[2][0] * r_exp[2][0];
        assert!(
            axis_dot >= 0.995,
            "landmark {idx} principal X-axis alignment dot {axis_dot} below 0.995"
        );
    }
}

#[test]
fn cpu_packed_splats_preserve_asymmetric_landmark_orientation() {
    let landmarks = asymmetric_landmarks();
    let mut splats = generate_synthetic_canopy_asset(600, 7, false);
    splats.extend_from_slice(&landmarks);

    let (encoded, _) = encode_atlas(&splats, &AtlasOptions::no_pruning()).unwrap();
    let planes = decode_atlas_planes(&encoded).unwrap();
    let packed = planes.pack_gpu_splats();
    assert_eq!(packed.len(), splats.len());
    verify_landmarks_unpacked(&planes.header, &packed, &landmarks);
}

#[test]
fn gpu_atlas_unpack_bit_exact_parity_and_landmark_orientation() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping live AtlasLC GPU parity test.");
        return;
    };

    let landmarks = asymmetric_landmarks();
    let mut reconstructor = AtlasReconstructor::new(&device);

    // Exercise multi-workgroup (> 1024 splats = > 256 words) and all tail mod-4 remainders
    // (0, 1, 2, 3), full 10-bit & compact 8-bit rotations, 12/14/16-bit positions, and
    // Zstd/rANS/Raw plane codecs.
    let configs = [
        (1103usize, 16u8, false, PlaneCodec::Zstd),
        (1024usize, 16u8, true, PlaneCodec::Zstd),
        (777usize, 16u8, false, PlaneCodec::Zstd),
        (515usize, 14u8, true, PlaneCodec::Rans),
        (4usize, 16u8, false, PlaneCodec::Raw),
        (3usize, 12u8, false, PlaneCodec::Raw),
        (2usize, 16u8, true, PlaneCodec::Zstd),
        (1usize, 16u8, true, PlaneCodec::Zstd),
    ];

    let mut settled_gen: Option<u64> = None;

    for (base_count, pos_bits, compact_rot, plane_codec) in configs {
        let mut splats = if base_count <= 3 {
            landmarks[..base_count].to_vec()
        } else {
            let mut cloud = generate_synthetic_canopy_asset(base_count - 3, 19, false);
            cloud.extend_from_slice(&landmarks);
            cloud
        };
        let opts = AtlasOptions {
            retention_ratio: 1.0,
            pos_bits,
            compact_rot,
            plane_codec,
            ..AtlasOptions::default()
        };
        let (encoded, _) = encode_atlas(&splats, &opts).unwrap();
        let planes = decode_atlas_planes(&encoded).unwrap();

        let cpu_packed = planes.pack_gpu_splats();
        let cpu_flat = planes.pack_gpu_splats_flat();

        let gpu_flat = reconstructor
            .unpack_to_u32_vec(&device, &queue, &planes)
            .unwrap();
        assert_eq!(
            gpu_flat, cpu_flat,
            "GPU vs CPU flat u32 mismatch (n={}, pos_bits={pos_bits}, compact_rot={compact_rot}, codec={plane_codec:?})",
            splats.len()
        );
        assert_eq!(reconstructor.last_count(), planes.header.splat_count);

        let gpu_packed = reconstructor
            .unpack_to_vec(&device, &queue, &planes)
            .unwrap();
        assert_eq!(gpu_packed, cpu_packed);

        if base_count >= 3 && pos_bits == 16 {
            verify_landmarks_unpacked(&planes.header, &gpu_packed, &landmarks);
        }

        // Also verify zero-copy GPU-resident `unpack()` path succeeds without readback.
        let buf = reconstructor.unpack(&device, &queue, &planes).unwrap();
        assert!(buf.size() >= (splats.len() as u64) * 16);

        // After the largest config (1103 splats) allocates capacity, all subsequent unpacks
        // at <= capacity (including full-rot <-> compact-rot switches) must perform zero
        // GPU buffer reallocations and zero bind-group rebuilds.
        if let Some(expected_gen) = settled_gen {
            assert_eq!(
                reconstructor.buffer_generation(),
                expected_gen,
                "unexpected GPU buffer reallocation / bind-group rebuild for count <= capacity"
            );
        } else {
            assert!(reconstructor.capacity_splats() >= base_count);
            settled_gen = Some(reconstructor.buffer_generation());
        }
        splats.clear();
    }
}

fn verify_render_gaussians_match_cpu(
    header: &AtlasHeader,
    cpu_packed: &[GpuPackedSplat],
    gpu_render: &[RenderGaussian],
) {
    assert_eq!(gpu_render.len(), cpu_packed.len());
    for (i, (packed, g)) in cpu_packed.iter().zip(gpu_render.iter()).enumerate() {
        let cpu = packed.unpack(header);
        for axis in 0..3 {
            let err = (g.pos_alpha[axis] - cpu.pos[axis]).abs();
            assert!(err <= 1e-4, "splat {i} pos[{axis}] err {err} > 1e-4");
            let exp_s = cpu.scale[axis].exp();
            let s_err = (g.scale_logit_op[axis] - exp_s).abs();
            let s_tol = 1e-4 + exp_s.abs() * 1e-4;
            assert!(
                s_err <= s_tol,
                "splat {i} exp(scale[{axis}]) err {s_err} > {s_tol}"
            );
            let sh_err = (g.sh_dc_pad[axis] - cpu.sh_dc[axis]).abs();
            assert!(sh_err <= 1e-4, "splat {i} sh_dc[{axis}] err {sh_err} > 1e-4");
        }
        assert_eq!(g.sh_dc_pad[3], 0.0);

        let logit_err = (g.scale_logit_op[3] - cpu.opacity).abs();
        assert!(logit_err <= 1e-4, "splat {i} logit_op err {logit_err}");
        let expected_alpha = 1.0 / (1.0 + (-cpu.opacity.clamp(-80.0, 80.0)).exp());
        let alpha_err = (g.pos_alpha[3] - expected_alpha).abs();
        assert!(alpha_err <= 1e-4, "splat {i} alpha err {alpha_err}");

        assert!(
            g.rot_quat[0] >= -1e-6,
            "splat {i} quaternion w={} not canonicalized >= 0",
            g.rot_quat[0]
        );
        let qdot = quaternion_dot_abs(g.rot_quat, cpu.rot);
        assert!(
            qdot >= 0.99999,
            "splat {i} GPU dequant quat dot {qdot} < 0.99999"
        );
        let r = quaternion_to_rotation_matrix(g.rot_quat);
        let det = rotation_matrix_det(&r);
        assert!(
            (det - 1.0).abs() <= 1e-4,
            "splat {i} GPU dequant det(R) = {det} (expected +1.0)"
        );
    }
}

#[test]
fn gpu_atlas_unpredict_and_dequant_bit_exact_parity_across_all_predictors() {
    let Some((device, queue)) = request_headless_device() else {
        eprintln!("No headless GPU adapter available; skipping GPU unpredict/dequant parity test.");
        return;
    };

    let landmarks = asymmetric_landmarks();
    let mut reconstructor = AtlasReconstructor::new(&device);

    // Test every predictor explicitly (Raw, LeftDelta, Med2d, Paeth2d) plus auto-selected
    // predictor, across Zstd & rANS, full & compact rot, 12/14/16-bit pos, and both
    // W % 4 == 0 wavefront and non-multiple-of-4 counts.
    let cases: &[(usize, u8, bool, PlaneCodec, Option<AtlasPredictor>)] = &[
        (1103, 16, false, PlaneCodec::Zstd, Some(AtlasPredictor::Med2d)),
        (1024, 16, false, PlaneCodec::Zstd, Some(AtlasPredictor::Paeth2d)),
        (777, 16, true, PlaneCodec::Rans, Some(AtlasPredictor::LeftDelta)),
        (515, 14, true, PlaneCodec::Rans, Some(AtlasPredictor::Raw)),
        (603, 16, false, PlaneCodec::Zstd, None),
        (5, 12, false, PlaneCodec::Raw, Some(AtlasPredictor::Paeth2d)),
        (3, 16, true, PlaneCodec::Zstd, Some(AtlasPredictor::Med2d)),
        (1, 16, false, PlaneCodec::Raw, Some(AtlasPredictor::LeftDelta)),
    ];

    let mut settled_gen: Option<u64> = None;

    for &(base_count, pos_bits, compact_rot, plane_codec, predictor) in cases {
        let splats = if base_count <= 3 {
            landmarks[..base_count].to_vec()
        } else {
            let mut cloud = generate_synthetic_canopy_asset(base_count - 3, 29, false);
            cloud.extend_from_slice(&landmarks);
            cloud
        };
        let opts = AtlasOptions {
            retention_ratio: 1.0,
            pos_bits,
            compact_rot,
            plane_codec,
            predictor,
            ..AtlasOptions::default()
        };
        let (encoded, _) = encode_atlas(&splats, &opts).unwrap();
        let cpu_planes = decode_atlas_planes(&encoded).unwrap();
        let cpu_flat = cpu_planes.pack_gpu_splats_flat();
        let cpu_packed = cpu_planes.pack_gpu_splats();
        let raw_planes = decode_atlas_raw_planes(&encoded).unwrap();

        // 1. GPU unpredict + unpack must be 100% bit-exact with CPU decode_atlas_planes().
        let gpu_flat = reconstructor
            .unpack_raw_to_u32_vec(&device, &queue, &raw_planes)
            .unwrap();
        assert_eq!(
            gpu_flat, cpu_flat,
            "GPU unpredict+unpack mismatch (n={base_count}, pos_bits={pos_bits}, compact={compact_rot}, pred={predictor:?})"
        );

        // 2. Standalone dequantize_to_vec() on the unpacked buffer must match CPU unpack.
        let gpu_render_step = reconstructor
            .dequantize_to_vec(&device, &queue, &raw_planes.header)
            .unwrap();
        verify_render_gaussians_match_cpu(&raw_planes.header, &cpu_packed, &gpu_render_step);

        // 3. Fused single-submission raw -> unpredict -> unpack -> dequantize must match exactly.
        let gpu_render_fused = reconstructor
            .unpack_and_dequantize_raw_to_vec(&device, &queue, &raw_planes)
            .unwrap();
        assert_eq!(gpu_render_fused, gpu_render_step);

        // 4. Verify zero-copy GPU-resident entry points (`unpack_raw_planes_on_gpu`,
        // `dequantize_on_gpu`, `unpack_and_dequantize_raw`) and buffer/bind-group reuse.
        let _ = reconstructor
            .unpack_raw_planes_on_gpu(&device, &queue, &raw_planes)
            .unwrap();
        let _ = reconstructor
            .dequantize_on_gpu(&device, &queue, &raw_planes.header)
            .unwrap();
        let render_buf = reconstructor
            .unpack_and_dequantize_raw(&device, &queue, &raw_planes)
            .unwrap();
        assert!(render_buf.size() >= (splats.len() as u64) * 64);

        if let Some(expected_gen) = settled_gen {
            assert_eq!(
                reconstructor.buffer_generation(),
                expected_gen,
                "unexpected GPU buffer reallocation / bind-group rebuild at <= capacity"
            );
        } else {
            settled_gen = Some(reconstructor.buffer_generation());
        }
    }

    // Also exercise the non-multiple-of-4 width fallback explicitly by fabricating a small
    // 5x3 raw atlas (W = 5, H = 3) across LeftDelta, Med2d, and Paeth2d.
    let small_splats = generate_synthetic_canopy_asset(15, 77, false);
    for pred in [
        AtlasPredictor::LeftDelta,
        AtlasPredictor::Med2d,
        AtlasPredictor::Paeth2d,
    ] {
        let opts = AtlasOptions {
            retention_ratio: 1.0,
            predictor: Some(pred),
            plane_codec: PlaneCodec::Raw,
            ..AtlasOptions::default()
        };
        let (encoded, _) = encode_atlas(&small_splats, &opts).unwrap();
        let mut raw = decode_atlas_raw_planes(&encoded).unwrap();
        // Reshape the 15+ pixels to 5x3 (W % 4 != 0) to hit the sequential WGSL fallback.
        raw.header.atlas_width = 5;
        raw.header.atlas_height = 3;
        raw.header.splat_count = 15;
        for p in [
            &mut raw.pos_x_hi,
            &mut raw.pos_x_lo,
            &mut raw.pos_y_hi,
            &mut raw.pos_y_lo,
            &mut raw.pos_z_hi,
            &mut raw.pos_z_lo,
            &mut raw.scale_x,
            &mut raw.scale_y,
            &mut raw.scale_z,
            &mut raw.rot_0,
            &mut raw.rot_1,
            &mut raw.rot_2,
            &mut raw.opacity,
            &mut raw.sh_dc_r,
            &mut raw.sh_dc_g,
            &mut raw.sh_dc_b,
        ] {
            p.truncate(15);
        }
        if let Some(ref mut r3) = raw.rot_3 {
            r3.truncate(15);
        }
        let cpu_unpred = raw.unpredict_cpu().unwrap();
        let cpu_flat = cpu_unpred.pack_gpu_splats_flat();
        let gpu_flat = reconstructor
            .unpack_raw_to_u32_vec(&device, &queue, &raw)
            .unwrap();
        assert_eq!(
            gpu_flat, cpu_flat,
            "non-multiple-of-4 width (5x3) GPU unpredict mismatch for {pred:?}"
        );
    }
}
