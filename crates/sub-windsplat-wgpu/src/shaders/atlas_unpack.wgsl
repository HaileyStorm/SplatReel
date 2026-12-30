// Portable WGSL compute shader for AtlasLC (WSA1) 2D attribute atlas unpacking.
//
// Unpacks quantized 2D attribute planes (`array<u32>`, packed little-endian 4 bytes/word)
// directly into a 16-byte-per-splat `array<vec4<u32>>` GPU-resident storage buffer using
// 100% pure integer arithmetic compatible with baseline `naga::Capabilities::empty()`.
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

fn read_plane_byte(plane_idx: u32, splat_idx: u32) -> u32 {
    let word_idx = plane_idx * params.plane_stride_words + (splat_idx >> 2u);
    let shift = (splat_idx & 3u) * 8u;
    return (planes[word_idx] >> shift) & 0xffu;
}

fn scale_pos_to_u16(hi: u32, lo: u32, pos_bits: u32) -> u32 {
    let raw = (hi << 8u) | lo;
    if (pos_bits == 16u) {
        return raw;
    }
    let qmax = (1u << pos_bits) - 1u;
    let half = qmax >> 1u;
    return (raw * 65535u + half) / qmax;
}

@compute @workgroup_size(256)
fn atlas_unpack(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.y * params.dispatch_row_stride + gid.x;
    if (idx >= params.splat_count) {
        return;
    }

    let px16 = scale_pos_to_u16(read_plane_byte(0u, idx), read_plane_byte(1u, idx), params.pos_bits);
    let py16 = scale_pos_to_u16(read_plane_byte(2u, idx), read_plane_byte(3u, idx), params.pos_bits);
    let pz16 = scale_pos_to_u16(read_plane_byte(4u, idx), read_plane_byte(5u, idx), params.pos_bits);

    let sx = read_plane_byte(6u, idx);
    let sy = read_plane_byte(7u, idx);
    let sz = read_plane_byte(8u, idx);

    let r0 = read_plane_byte(9u, idx);
    let r1 = read_plane_byte(10u, idx);
    let r2 = read_plane_byte(11u, idx);

    var k: u32 = 0u;
    var c0: u32 = 0u;
    var c1: u32 = 0u;
    var c2: u32 = 0u;
    if ((params.flags & 2u) != 0u) {
        k = (r0 & 1u) | ((r1 & 1u) << 1u);
        c0 = r0 >> 1u;
        c1 = r1 >> 1u;
        c2 = r2 & 0x7fu;
    } else {
        let r3 = read_plane_byte(16u, idx);
        k = r3 & 3u;
        let u0 = (r0 << 2u) | ((r3 >> 2u) & 3u);
        let u1 = (r1 << 2u) | ((r3 >> 4u) & 3u);
        let u2 = (r2 << 2u) | ((r3 >> 6u) & 3u);
        c0 = (u0 * 127u + 511u) / 1023u;
        c1 = (u1 * 127u + 511u) / 1023u;
        c2 = (u2 * 127u + 511u) / 1023u;
    }
    let rot24 = k | (c0 << 2u) | (c1 << 9u) | (c2 << 16u);

    let op = read_plane_byte(12u, idx);
    let dc_r = read_plane_byte(13u, idx);
    let dc_g = read_plane_byte(14u, idx);
    let dc_b = read_plane_byte(15u, idx);

    let w0 = px16 | (py16 << 16u);
    let w1 = pz16 | (sx << 16u) | (sy << 24u);
    let w2 = sz | (rot24 << 8u);
    let w3 = dc_r | (dc_g << 8u) | (dc_b << 16u) | (op << 24u);
    output[idx] = vec4<u32>(w0, w1, w2, w3);
}
