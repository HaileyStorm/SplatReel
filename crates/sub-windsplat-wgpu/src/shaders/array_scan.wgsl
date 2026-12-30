// Portable hierarchical array prefix scan (workgroup size 256).
// Supports:
//   mode = 0 : inclusive segmented slope monoid scan
//   mode = 1 : inclusive segmented depth monoid scan
//   mode = 2 : exclusive u32 sum scan (for radix sort tile histograms)
//   mode = 3 : inclusive u32 sum scan (for upper levels of radix sort scan)

struct ArrayScanParams {
    len: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: ArrayScanParams;
@group(0) @binding(1) var<storage, read_write> data: array<u32>;
@group(0) @binding(2) var<storage, read_write> sums: array<u32>;

var<workgroup> smem_a: array<u32, 256>;
var<workgroup> smem_b: array<u32, 256>;

fn combine_val(a: u32, b: u32, mode: u32) -> u32 {
    if (mode == 0u) {
        if ((b & 0x10000u) != 0u) {
            return b;
        }
        let dx = (a + b) & 0xffu;
        let dy = ((a >> 8u) + (b >> 8u)) & 0xffu;
        return dx | (dy << 8u) | (a & 0x10000u);
    }
    if (mode == 1u) {
        if ((b & 0x10000u) != 0u) {
            return b;
        }
        return ((a + b) & 0xffffu) | (a & 0x10000u);
    }
    return a + b;
}

@compute @workgroup_size(256)
fn array_scan_local(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let k = wg_id.x * 256u + tid;
    var val = 0u;
    if (k < params.len) {
        val = data[k];
    }

    smem_a[tid] = val;
    workgroupBarrier();

    for (var p = 0u; p < 4u; p = p + 1u) {
        let s1 = 1u << (p * 2u);
        var v1 = smem_a[tid];
        if (tid >= s1) {
            v1 = combine_val(smem_a[tid - s1], v1, params.mode);
        }
        smem_b[tid] = v1;
        workgroupBarrier();

        let s2 = s1 << 1u;
        var v2 = smem_b[tid];
        if (tid >= s2) {
            v2 = combine_val(smem_b[tid - s2], v2, params.mode);
        }
        smem_a[tid] = v2;
        workgroupBarrier();
    }

    if (k < params.len) {
        if (params.mode == 2u) {
            var excl = 0u;
            if (tid > 0u) {
                excl = smem_a[tid - 1u];
            }
            data[k] = excl;
        } else {
            data[k] = smem_a[tid];
        }
    }
    if (tid == 255u) {
        sums[wg_id.x] = smem_a[255u];
    }
}

@compute @workgroup_size(256)
fn array_scan_add(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let k = wg_id.x * 256u + lid.x;
    if (wg_id.x == 0u || k >= params.len) {
        return;
    }
    data[k] = combine_val(sums[wg_id.x - 1u], data[k], params.mode);
}
