// Portable WGSL Stage 1 segmented inclusive scan over ComputeSite slopes and depths.
// Zero subgroup requirements; zero spin-wait / decoupled-lookback.
//
// Invariant: temporal `reference != 0` resets slope prefix runs ONLY, never depth runs.
// Base sites (0..split) are scanned first, then ink sites (split..count) read finalized
// base surfaces via `link` (1-based into 0..split) or `split - 1`.

struct ScanParams {
    offset: u32,
    len: u32,
    mode: u32, // 0 = slope, 1 = depth
    anchor_count: u32,
};

struct ComputeSite {
    xy: u32,
    shape: u32,
    pigment: u32,
    surface: u32,
    link: u32,
    reference: u32,
};

@group(0) @binding(0) var<uniform> params: ScanParams;
@group(0) @binding(1) var<storage, read> sites: array<ComputeSite>;
@group(0) @binding(2) var<storage, read> anchor_surfaces: array<u32>;
@group(0) @binding(3) var<storage, read_write> surfaces: array<u32>;
@group(0) @binding(4) var<storage, read_write> scan_vals: array<u32>;
@group(0) @binding(5) var<storage, read_write> block_sums: array<u32>;

var<workgroup> smem_a: array<u32, 256>;
var<workgroup> smem_b: array<u32, 256>;

fn combine_monoid(a: u32, b: u32, mode: u32) -> u32 {
    if (mode == 0u) {
        if ((b & 0x10000u) != 0u) {
            return b;
        }
        let dx = (a + b) & 0xffu;
        let dy = ((a >> 8u) + (b >> 8u)) & 0xffu;
        return dx | (dy << 8u) | (a & 0x10000u);
    }
    if ((b & 0x10000u) != 0u) {
        return b;
    }
    return ((a + b) & 0xffffu) | (a & 0x10000u);
}

@compute @workgroup_size(256)
fn site_scan_local(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let tid = lid.x;
    let k = wg_id.x * 256u + tid;
    var val = 0u;

    if (k < params.len) {
        let i = params.offset + k;
        let s = sites[i];
        let link = s.link & 0x00ffffffu;
        let has_link = link != 0u && link <= params.offset;

        if (params.mode == 0u) {
            // Slope segmented scan: reference != 0 resets slope run from anchor_surfaces.
            let ref_idx = s.reference;
            var flag = 0u;
            var base_surf = 0u;
            if (ref_idx != 0u) {
                flag = 1u;
                if (ref_idx <= params.anchor_count) {
                    base_surf = anchor_surfaces[ref_idx - 1u];
                }
            } else if (has_link) {
                flag = 1u;
                base_surf = surfaces[link - 1u];
            } else if (k == 0u) {
                flag = 1u;
                if (i != 0u) {
                    base_surf = surfaces[i - 1u];
                }
            }
            let dx = ((s.surface >> 16u) + (base_surf >> 16u)) & 0xffu;
            let dy = ((s.surface >> 24u) + (base_surf >> 24u)) & 0xffu;
            val = dx | (dy << 8u) | (flag << 16u);
        } else {
            // Depth segmented scan: reference NEVER resets depth; only link != 0 or slice head resets.
            let j = select(i, link, has_link);
            var prev_surf = 0u;
            var at = 0u;
            if (j != 0u) {
                prev_surf = surfaces[j - 1u];
                at = sites[j - 1u].xy;
            }
            let sx = i32(s.xy & 0xffffu);
            let sy = i32(s.xy >> 16u);
            let ax = i32(at & 0xffffu);
            let ay = i32(at >> 16u);
            let fdx = i32((prev_surf >> 16u) & 0xffu) - 128;
            let fdy = i32(prev_surf >> 24u) - 128;
            let dot = (sx - ax) * fdx + (sy - ay) * fdy;
            let dz = s.surface & 0xffffu;
            let unzig = ((dz >> 1u) ^ (0u - (dz & 1u))) & 0xffffu;
            let step = (bitcast<u32>(dot * 3 / 50) + unzig) & 0xffffu;

            var flag = 0u;
            var base_z = 0u;
            if (has_link) {
                flag = 1u;
                base_z = surfaces[link - 1u] & 0xffffu;
            } else if (k == 0u) {
                flag = 1u;
                if (i != 0u) {
                    base_z = surfaces[i - 1u] & 0xffffu;
                }
            }
            val = ((base_z + step) & 0xffffu) | (flag << 16u);
        }
    }

    smem_a[tid] = val;
    workgroupBarrier();

    for (var p = 0u; p < 4u; p = p + 1u) {
        let s1 = 1u << (p * 2u);
        var v1 = smem_a[tid];
        if (tid >= s1) {
            v1 = combine_monoid(smem_a[tid - s1], v1, params.mode);
        }
        smem_b[tid] = v1;
        workgroupBarrier();

        let s2 = s1 << 1u;
        var v2 = smem_b[tid];
        if (tid >= s2) {
            v2 = combine_monoid(smem_b[tid - s2], v2, params.mode);
        }
        smem_a[tid] = v2;
        workgroupBarrier();
    }

    if (k < params.len) {
        scan_vals[k] = smem_a[tid];
    }
    if (tid == 255u) {
        block_sums[wg_id.x] = smem_a[255u];
    }
}

@compute @workgroup_size(256)
fn site_scan_apply(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let k = wg_id.x * 256u + lid.x;
    if (k >= params.len) {
        return;
    }
    var v = scan_vals[k];
    if (wg_id.x > 0u) {
        v = combine_monoid(block_sums[wg_id.x - 1u], v, params.mode);
    }
    let i = params.offset + k;
    if (params.mode == 0u) {
        surfaces[i] = (v & 0xffffu) << 16u;
    } else {
        surfaces[i] = (surfaces[i] & 0xffff0000u) | (v & 0xffffu);
    }
}
