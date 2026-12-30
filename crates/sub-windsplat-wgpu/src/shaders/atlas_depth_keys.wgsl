// Portable WGSL compute shader for 3DGS camera-space depth key generation.
//
// Reads `array<RenderGaussian>` (from `AtlasReconstructor::render_buffer()`) and computes
// order-preserving sortable `u32` depth keys (back-to-front by default for 3DGS alpha
// blending, or front-to-back, with optional near-plane culling) plus identity indices.
// Strictly compatible with baseline `naga::Capabilities::empty()`.

struct RenderGaussian {
    pos_alpha: vec4<f32>,
    scale_logit_op: vec4<f32>,
    rot_quat: vec4<f32>,
    sh_dc_pad: vec4<f32>,
};

struct DepthKeyParams {
    cam_pos: vec3<f32>,
    near_plane: f32,
    cam_fwd: vec3<f32>,
    flags: u32,
    splat_count: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
};

struct KeyIdx {
    key: u32,
    idx: u32,
};

@group(0) @binding(0) var<uniform> params: DepthKeyParams;
@group(0) @binding(1) var<storage, read> gaussians: array<RenderGaussian>;
@group(0) @binding(2) var<storage, read_write> pairs_out: array<KeyIdx>;

fn float_to_sortable_u32(val: f32) -> u32 {
    // Canonicalize -0.0 to +0.0 so both map to identical tie keys.
    let bits = select(bitcast<u32>(val), 0u, val == 0.0);
    let mask = select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);
    return bits ^ mask;
}

@compute @workgroup_size(256)
fn atlas_depth_keys(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y * params.dispatch_row_stride + gid.x;
    if (i >= params.splat_count) {
        return;
    }

    let pos = gaussians[i].pos_alpha.xyz;
    let depth = dot(pos - params.cam_pos, params.cam_fwd);

    let front_to_back = (params.flags & 1u) != 0u;
    let cull_near = (params.flags & 2u) != 0u;

    var key: u32;
    if (cull_near && depth < params.near_plane) {
        key = 0xffffffffu;
    } else {
        let asc = float_to_sortable_u32(depth);
        key = select(0xffffffffu - asc, asc, front_to_back);
    }

    pairs_out[i] = KeyIdx(key, i);
}
