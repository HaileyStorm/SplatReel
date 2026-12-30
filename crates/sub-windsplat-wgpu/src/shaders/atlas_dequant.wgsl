// Portable WGSL compute shader for render-ready AtlasLC (WSA1) Gaussian dequantization.
//
// Transforms packed 16-byte `array<vec4<u32>>` splats (produced by `atlas_unpack.wgsl`)
// + uniform `AtlasDequantParams` into 64-byte `array<RenderGaussian>` records ready for
// Vulkan / WebGPU 3DGS rasterizers. Strictly compatible with `naga::Capabilities::empty()`.

struct AtlasDequantParams {
    splat_count: u32,
    dispatch_row_stride: u32,
    dst_offset: u32,
    _pad1: u32,
    pos_min_m: vec4<f32>,
    pos_step_m: vec4<f32>,
    attr_min: vec4<f32>,
    attr_step: vec4<f32>,
};

struct RenderGaussian {
    pos_alpha: vec4<f32>,
    scale_logit_op: vec4<f32>,
    rot_quat: vec4<f32>,
    sh_dc_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: AtlasDequantParams;
@group(0) @binding(1) var<storage, read> packed_splats: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> render_out: array<RenderGaussian>;

const FRAC_1_SQRT_2: f32 = 0.7071067811865476;
const STEP_7: f32 = 0.011135540018685789; // (2.0 / 127.0) * FRAC_1_SQRT_2

@compute @workgroup_size(256)
fn atlas_dequant(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * params.dispatch_row_stride + gid.x;
    if (idx >= params.splat_count) {
        return;
    }

    let rec = packed_splats[idx];
    let w0 = rec.x;
    let w1 = rec.y;
    let w2 = rec.z;
    let w3 = rec.w;

    let px = f32(w0 & 0xffffu) * params.pos_step_m.x + params.pos_min_m.x;
    let py = f32((w0 >> 16u) & 0xffffu) * params.pos_step_m.y + params.pos_min_m.y;
    let pz = f32(w1 & 0xffffu) * params.pos_step_m.z + params.pos_min_m.z;

    let sx_log = f32((w1 >> 16u) & 0xffu) * params.attr_step.x + params.attr_min.x;
    let sy_log = f32((w1 >> 24u) & 0xffu) * params.attr_step.x + params.attr_min.x;
    let sz_log = f32(w2 & 0xffu) * params.attr_step.x + params.attr_min.x;
    let scale_lin = vec3<f32>(exp(sx_log), exp(sy_log), exp(sz_log));

    let rot24 = w2 >> 8u;
    let largest_idx = rot24 & 3u;
    let c0 = f32((rot24 >> 2u) & 0x7fu) * STEP_7 - FRAC_1_SQRT_2;
    let c1 = f32((rot24 >> 9u) & 0x7fu) * STEP_7 - FRAC_1_SQRT_2;
    let c2 = f32((rot24 >> 16u) & 0x7fu) * STEP_7 - FRAC_1_SQRT_2;
    let largest = sqrt(max(0.0, 1.0 - (c0 * c0 + c1 * c1 + c2 * c2)));

    var q = vec4<f32>(c0, c1, c2, largest);
    if (largest_idx == 0u) {
        q = vec4<f32>(largest, c0, c1, c2);
    } else if (largest_idx == 1u) {
        q = vec4<f32>(c0, largest, c1, c2);
    } else if (largest_idx == 2u) {
        q = vec4<f32>(c0, c1, largest, c2);
    }
    let norm_sq = dot(q, q);
    if (norm_sq > 1e-12) {
        q = q * inverseSqrt(norm_sq);
    } else {
        q = vec4<f32>(1.0, 0.0, 0.0, 0.0);
    }
    if (q.x < 0.0) {
        q = -q;
    }

    let dc_r = f32(w3 & 0xffu) * params.attr_step.y + params.attr_min.y;
    let dc_g = f32((w3 >> 8u) & 0xffu) * params.attr_step.y + params.attr_min.y;
    let dc_b = f32((w3 >> 16u) & 0xffu) * params.attr_step.y + params.attr_min.y;

    let logit_op = f32((w3 >> 24u) & 0xffu) * params.attr_step.z + params.attr_min.z;
    let alpha = 1.0 / (1.0 + exp(-clamp(logit_op, -80.0, 80.0)));

    render_out[params.dst_offset + idx] = RenderGaussian(
        vec4<f32>(px, py, pz, alpha),
        vec4<f32>(scale_lin, logit_op),
        q,
        vec4<f32>(dc_r, dc_g, dc_b, 0.0),
    );
}
