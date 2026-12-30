// Portable WGSL Stage 3: ComputePatch replacement replay (deterministic last-wins)
// and 16-byte Point packing directly into vec4<u32> GPU-resident output buffer.

struct PackParams {
    n: u32,
    patch_count: u32,
    _pad0: u32,
    _pad1: u32,
};

struct ComputeSite {
    xy: u32,
    shape: u32,
    pigment: u32,
    surface: u32,
    link: u32,
    reference: u32,
};

struct ComputePatch {
    to: u32,
    src_idx: u32,
};

struct KeyIdx {
    key: u32,
    idx: u32,
};

@group(0) @binding(0) var<uniform> params: PackParams;
@group(0) @binding(1) var<storage, read> sites: array<ComputeSite>;
@group(0) @binding(2) var<storage, read> surfaces: array<u32>;
@group(0) @binding(3) var<storage, read> patches: array<ComputePatch>;
@group(0) @binding(4) var<storage, read_write> patch_win: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> pairs: array<KeyIdx>;
@group(0) @binding(6) var<storage, read_write> output: array<vec4<u32>>;

@compute @workgroup_size(256)
fn patch_mark(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.patch_count) {
        return;
    }
    let to = patches[p].to;
    if (to < params.n) {
        atomicMax(&patch_win[to], p + 1u);
    }
}

@compute @workgroup_size(256)
fn patch_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.patch_count) {
        return;
    }
    let edit = patches[p];
    if (edit.to < params.n && edit.src_idx < params.n && atomicLoad(&patch_win[edit.to]) == p + 1u) {
        pairs[edit.to].idx = edit.src_idx;
    }
}

@compute @workgroup_size(256)
fn pack_points(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_pos = gid.x;
    if (out_pos >= params.n) {
        return;
    }
    let src_idx = pairs[out_pos].idx;
    if (src_idx >= params.n) {
        return;
    }
    let s = sites[src_idx];
    let surf = surfaces[src_idx];

    let g = (s.pigment >> 8u) & 0xffu;
    let r = ((s.pigment & 0xffu) + g) & 0xffu;
    let b = (((s.pigment >> 16u) & 0xffu) + g) & 0xffu;
    let angle = (s.pigment >> 24u) & 0xffu;

    let major = (s.shape >> 8u) & 0xffu;
    let minor = (s.shape >> 16u) & 0xffu;
    let thickness = (s.shape >> 24u) & 0xffu;
    let a = (s.link >> 24u) & 0xffu;

    let w0 = s.xy;
    let w1 = surf;
    let w2 = major | (minor << 8u) | (angle << 16u) | (thickness << 24u);
    let w3 = r | (g << 8u) | (b << 16u) | (a << 24u);
    output[out_pos] = vec4<u32>(w0, w1, w2, w3);
}
