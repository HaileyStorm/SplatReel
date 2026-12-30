// Portable WGSL Stage 2: 19-bit Stable LSD Radix Sort (7 + 7 + 5 bits, 128 bins).
// Sorts compact 8-byte (key, idx) pairs leaving 24-byte ComputeSite stationary.
// Uses deterministic 256-bit-per-digit shared-memory bitmasks (4 KiB workgroup mem)
// for 100% stable intra-tile ranking with zero subgroup dependency and zero spin-waits.

struct RadixParams {
    n: u32,
    shift: u32,
    mask: u32,
    num_tiles: u32,
    device_depth: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct ComputeSite {
    xy: u32,
    shape: u32,
    pigment: u32,
    surface: u32,
    link: u32,
    reference: u32,
};

struct KeyIdx {
    key: u32,
    idx: u32,
};

@group(0) @binding(0) var<uniform> params: RadixParams;
@group(0) @binding(1) var<storage, read> sites: array<ComputeSite>;
@group(0) @binding(2) var<storage, read_write> surfaces: array<u32>;
@group(0) @binding(3) var<storage, read> pairs_in: array<KeyIdx>;
@group(0) @binding(4) var<storage, read_write> pairs_out: array<KeyIdx>;
@group(0) @binding(5) var<storage, read_write> tile_hists: array<u32>;

var<workgroup> hist: array<atomic<u32>, 128>;
var<workgroup> masks: array<atomic<u32>, 1024>;

@compute @workgroup_size(256)
fn init_keys(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n) {
        return;
    }
    let s = sites[i];
    var surf: u32;
    if (params.device_depth != 0u) {
        surf = surfaces[i];
    } else {
        surf = s.surface;
        surfaces[i] = surf;
    }
    let group = s.shape & 0xffu;
    let z = surf & 0xffffu;
    let key = (group << 16u) | (0xffffu - z);
    pairs_out[i] = KeyIdx(key, i);
}

@compute @workgroup_size(256)
fn radix_histogram(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    if (tid < 128u) {
        atomicStore(&hist[tid], 0u);
    }
    workgroupBarrier();

    let i = wg_id.x * 256u + tid;
    if (i < params.n) {
        let d = (pairs_in[i].key >> params.shift) & params.mask;
        atomicAdd(&hist[d], 1u);
    }
    workgroupBarrier();

    let num_bins = params.mask + 1u;
    if (tid < num_bins) {
        tile_hists[tid * params.num_tiles + wg_id.x] = atomicLoad(&hist[tid]);
    }
}

@compute @workgroup_size(256)
fn radix_scatter(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    atomicStore(&masks[tid], 0u);
    atomicStore(&masks[tid + 256u], 0u);
    atomicStore(&masks[tid + 512u], 0u);
    atomicStore(&masks[tid + 768u], 0u);
    workgroupBarrier();

    let i = wg_id.x * 256u + tid;
    var pair = KeyIdx(0u, 0u);
    var d = 0u;
    let word = tid >> 5u;
    if (i < params.n) {
        pair = pairs_in[i];
        d = (pair.key >> params.shift) & params.mask;
        atomicOr(&masks[d * 8u + word], 1u << (tid & 31u));
    }
    workgroupBarrier();

    if (i < params.n) {
        var local_rank = 0u;
        let base = d * 8u;
        for (var w = 0u; w < word; w = w + 1u) {
            local_rank += countOneBits(atomicLoad(&masks[base + w]));
        }
        let lower_mask = (1u << (tid & 31u)) - 1u;
        local_rank += countOneBits(atomicLoad(&masks[base + word]) & lower_mask);
        let dst = tile_hists[d * params.num_tiles + wg_id.x] + local_rank;
        pairs_out[dst] = pair;
    }
}
