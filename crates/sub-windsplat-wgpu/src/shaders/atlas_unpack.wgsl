// Portable WGSL compute shader for AtlasLC (WSA1) 2D attribute atlas unpacking.
//
// Coalesced word-level unpack: each invocation loads 1 packed little-endian `u32` word
// per plane once (4x fewer global memory reads than byte-per-thread) and unpacks up to
// 4 consecutive splats directly into a 16-byte-per-splat `array<vec4<u32>>` GPU-resident
// storage buffer using 100% pure integer arithmetic (`naga::Capabilities::empty()`).
//
// Plane ordering (`plane_stride_words = ceil(splat_count / 4)` words per plane):
//   0..5  : POS_X_HI, POS_X_LO, POS_Y_HI, POS_Y_LO, POS_Z_HI, POS_Z_LO
//   6..8  : SCALE_X, SCALE_Y, SCALE_Z
//   9..11 : ROT_0, ROT_1, ROT_2
//   12    : OPACITY
//   13..15: SH_DC_R, SH_DC_G, SH_DC_B
//   16    : ROT_3 (present and read only when `(flags & 2u) == 0u`)
//
// Output `vec4<u32>` bit layout (identical to `DecodedAtlasPlanes::pack_gpu_splats()`):
//   w0 = px16 | (py16 << 16)
//   w1 = pz16 | (sx << 16) | (sy << 24)
//   w2 = sz | (rot24 << 8)
//   w3 = dc_r | (dc_g << 8) | (dc_b << 16) | (op << 24)

struct AtlasUnpackParams {
    splat_count: u32,
    plane_stride_words: u32,
    flags: u32,
    pos_bits: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: AtlasUnpackParams;
@group(0) @binding(1) var<storage, read> planes: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<u32>>;

@compute @workgroup_size(256)
fn atlas_unpack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.y * params.dispatch_row_stride + gid.x;
    let s = params.plane_stride_words;
    if (w >= s) {
        return;
    }

    // Coalesced single-word loads per plane (each word holds 4 consecutive splat bytes).
    let px_hi_w = planes[w];
    let px_lo_w = planes[s + w];
    let py_hi_w = planes[2u * s + w];
    let py_lo_w = planes[3u * s + w];
    let pz_hi_w = planes[4u * s + w];
    let pz_lo_w = planes[5u * s + w];

    let sx_w = planes[6u * s + w];
    let sy_w = planes[7u * s + w];
    let sz_w = planes[8u * s + w];

    let r0_w = planes[9u * s + w];
    let r1_w = planes[10u * s + w];
    let r2_w = planes[11u * s + w];

    let op_w = planes[12u * s + w];
    let dc_r_w = planes[13u * s + w];
    let dc_g_w = planes[14u * s + w];
    let dc_b_w = planes[15u * s + w];

    let is_compact = (params.flags & 2u) != 0u;
    var r3_w: u32 = 0u;
    if (!is_compact) {
        r3_w = planes[16u * s + w];
    }

    let pos_bits = params.pos_bits;
    let is_pos16 = pos_bits == 16u;
    let qmax = (1u << pos_bits) - 1u;
    let half = qmax >> 1u;

    let base = w << 2u;
    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
        let idx = base + lane;
        if (idx >= params.splat_count) {
            break;
        }
        let sh = lane * 8u;

        let px_raw = (((px_hi_w >> sh) & 0xffu) << 8u) | ((px_lo_w >> sh) & 0xffu);
        let py_raw = (((py_hi_w >> sh) & 0xffu) << 8u) | ((py_lo_w >> sh) & 0xffu);
        let pz_raw = (((pz_hi_w >> sh) & 0xffu) << 8u) | ((pz_lo_w >> sh) & 0xffu);

        var px16: u32 = px_raw;
        var py16: u32 = py_raw;
        var pz16: u32 = pz_raw;
        if (!is_pos16) {
            px16 = (px_raw * 65535u + half) / qmax;
            py16 = (py_raw * 65535u + half) / qmax;
            pz16 = (pz_raw * 65535u + half) / qmax;
        }

        let sx = (sx_w >> sh) & 0xffu;
        let sy = (sy_w >> sh) & 0xffu;
        let sz = (sz_w >> sh) & 0xffu;

        let r0 = (r0_w >> sh) & 0xffu;
        let r1 = (r1_w >> sh) & 0xffu;
        let r2 = (r2_w >> sh) & 0xffu;

        var k: u32 = 0u;
        var c0: u32 = 0u;
        var c1: u32 = 0u;
        var c2: u32 = 0u;
        if (is_compact) {
            k = (r0 & 1u) | ((r1 & 1u) << 1u);
            c0 = r0 >> 1u;
            c1 = r1 >> 1u;
            c2 = r2 & 0x7fu;
        } else {
            let r3 = (r3_w >> sh) & 0xffu;
            k = r3 & 3u;
            let u0 = (r0 << 2u) | ((r3 >> 2u) & 3u);
            let u1 = (r1 << 2u) | ((r3 >> 4u) & 3u);
            let u2 = (r2 << 2u) | ((r3 >> 6u) & 3u);
            c0 = (u0 * 127u + 511u) / 1023u;
            c1 = (u1 * 127u + 511u) / 1023u;
            c2 = (u2 * 127u + 511u) / 1023u;
        }
        let rot24 = k | (c0 << 2u) | (c1 << 9u) | (c2 << 16u);

        let op = (op_w >> sh) & 0xffu;
        let dc_r = (dc_r_w >> sh) & 0xffu;
        let dc_g = (dc_g_w >> sh) & 0xffu;
        let dc_b = (dc_b_w >> sh) & 0xffu;

        let w0 = px16 | (py16 << 16u);
        let w1 = pz16 | (sx << 16u) | (sy << 24u);
        let w2 = sz | (rot24 << 8u);
        let w3 = dc_r | (dc_g << 8u) | (dc_b << 16u) | (op << 24u);
        output[idx] = vec4<u32>(w0, w1, w2, w3);
    }
}
