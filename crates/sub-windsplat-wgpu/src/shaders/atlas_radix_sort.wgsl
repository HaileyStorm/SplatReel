// Portable WGSL 32-bit stable hierarchical LSD radix sort (4 passes x 8 bits, 256 bins).
//
// Inspired by WebSplatter (`arxiv:2602.03207`) while remaining strictly compatible with
// baseline `naga::Capabilities::empty()` and WebGPU §14.1 storage-binding non-aliasing
// (each entry point uses its own non-overlapping single-group BindGroupLayout; zero
// subgroup ops, zero spin-waits, <= 8 KiB workgroup memory per entry point).

struct SortParams {
    n: u32,
    shift: u32,
    num_tiles: u32,
    _pad0: u32,
};

struct KeyIdx {
    key: u32,
    idx: u32,
};

// Shared dynamic-offset uniform across all three pass layouts:
//   - Radix layout  (radix_histogram, radix_scatter): bindings 0, 1, 2, 3
//   - Scan layout   (scan_local, scan_add)          : bindings 0, 4, 5
//   - Extract layout(extract_indices)               : bindings 0, 1, 6
@group(0) @binding(0) var<uniform> params: SortParams;
@group(0) @binding(1) var<storage, read> pairs_in: array<KeyIdx>;
@group(0) @binding(2) var<storage, read_write> pairs_out: array<KeyIdx>;
@group(0) @binding(3) var<storage, read_write> tile_hists: array<u32>;
@group(0) @binding(4) var<storage, read_write> scan_data: array<u32>;
@group(0) @binding(5) var<storage, read_write> scan_blocks: array<u32>;
@group(0) @binding(6) var<storage, read_write> sorted_indices: array<u32>;

var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> masks: array<atomic<u32>, 2048>;
var<workgroup> scan_scratch: array<u32, 256>;

@compute @workgroup_size(256)
fn radix_histogram(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    atomicStore(&hist[tid], 0u);
    workgroupBarrier();

    let i = wg_id.x * 256u + tid;
    if (i < params.n) {
        let d = (pairs_in[i].key >> params.shift) & 0xffu;
        atomicAdd(&hist[d], 1u);
    }
    workgroupBarrier();

    tile_hists[tid * params.num_tiles + wg_id.x] = atomicLoad(&hist[tid]);
}

@compute @workgroup_size(256)
fn radix_scatter(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    for (var k: u32 = 0u; k < 8u; k = k + 1u) {
        atomicStore(&masks[tid + k * 256u], 0u);
    }
    workgroupBarrier();

    let i = wg_id.x * 256u + tid;
    var pair = KeyIdx(0u, 0u);
    var d: u32 = 0u;
    let word = tid >> 5u;
    if (i < params.n) {
        pair = pairs_in[i];
        d = (pair.key >> params.shift) & 0xffu;
        atomicOr(&masks[d * 8u + word], 1u << (tid & 31u));
    }
    workgroupBarrier();

    if (i < params.n) {
        var local_rank: u32 = 0u;
        let base = d * 8u;
        for (var w: u32 = 0u; w < word; w = w + 1u) {
            local_rank = local_rank + countOneBits(atomicLoad(&masks[base + w]));
        }
        let lower_mask = (1u << (tid & 31u)) - 1u;
        local_rank = local_rank + countOneBits(atomicLoad(&masks[base + word]) & lower_mask);
        let dst = tile_hists[d * params.num_tiles + wg_id.x] + local_rank;
        pairs_out[dst] = pair;
    }
}

@compute @workgroup_size(256)
fn scan_local(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let gid_x = wg_id.x * 256u + tid;
    var val: u32 = 0u;
    if (gid_x < params.n) {
        val = scan_data[gid_x];
    }
    scan_scratch[tid] = val;
    workgroupBarrier();

    for (var offset: u32 = 1u; offset < 256u; offset = offset << 1u) {
        var addend: u32 = 0u;
        if (tid >= offset) {
            addend = scan_scratch[tid - offset];
        }
        workgroupBarrier();
        scan_scratch[tid] = scan_scratch[tid] + addend;
        workgroupBarrier();
    }

    let inclusive = scan_scratch[tid];
    let exclusive = inclusive - val;
    if (gid_x < params.n) {
        scan_data[gid_x] = exclusive;
    }
    if (tid == 255u) {
        scan_blocks[wg_id.x] = inclusive;
    }
}

@compute @workgroup_size(256)
fn scan_add(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let gid_x = wg_id.x * 256u + lid.x;
    if (gid_x < params.n) {
        scan_data[gid_x] = scan_data[gid_x] + scan_blocks[wg_id.x];
    }
}

@compute @workgroup_size(256)
fn extract_indices(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.n) {
        sorted_indices[i] = pairs_in[i].idx;
    }
}
