// Portable WGSL compute shader for AtlasLC (WSA1) GPU 2D inverse spatial prediction.
//
// Converts raw post-entropy `W x H` attribute plane residuals (`array<u32>`, 4 bytes/word LE)
// into reconstructed quantized planes matching CPU `unpredict_plane_u8` /
// `unpredict_plane_u16_split` bit-for-bit across all 4 predictors:
//   0 = RAW, 1 = LEFT_DELTA, 2 = MED_2D, 3 = PAETH_2D.
//
// Dispatch: 1 workgroup (`@workgroup_size(64)`) per logical plane job:
//   wid.x = 0..2  : paired 16-bit split zigzag position planes (X, Y, Z) -> planes (0,1), (2,3), (4,5)
//   wid.x = 3..12 : independent 8-bit planes 6..15 (ScaleXYZ, Rot0..2, Opacity, ShDcRGB)
//   wid.x = 13    : independent 8-bit plane 16 (Rot3, dispatched only when `(flags & 2u) == 0u`)
//
// When `atlas_width % 4 == 0` (all standard atlases), each workgroup runs a race-free,
// atomic-free 4-pixel word antidiagonal wavefront (`d = r + w_col`) with `storageBarrier()`.
// Non-multiple-of-4 widths fall back to a race-free single-lane sequential pass per plane.
// Strictly compatible with baseline `naga::Capabilities::empty()`.

struct AtlasUnpredictParams {
    atlas_width: u32,
    atlas_height: u32,
    plane_stride_words: u32,
    flags: u32,
    pred_lo: u32,
    pred_hi: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: AtlasUnpredictParams;
@group(0) @binding(1) var<storage, read> raw_planes: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_planes: array<u32>;

fn get_predictor(plane_idx: u32) -> u32 {
    if (plane_idx < 16u) {
        return (params.pred_lo >> (plane_idx * 2u)) & 3u;
    }
    return params.pred_hi & 3u;
}

fn zigzag_decode_u16(z: u32) -> u32 {
    let half_z = z >> 1u;
    let mask = select(0u, 0xffffu, (z & 1u) != 0u);
    return (half_z ^ mask) & 0xffffu;
}

fn med_pred_u32(a: u32, b: u32, c: u32) -> u32 {
    let ia = i32(a);
    let ib = i32(b);
    let ic = i32(c);
    let lo = min(ia, ib);
    let hi = max(ia, ib);
    return u32(clamp(ia + ib - ic, lo, hi));
}

fn paeth_pred_u32(a: u32, b: u32, c: u32) -> u32 {
    let ia = i32(a);
    let ib = i32(b);
    let ic = i32(c);
    let p = ia + ib - ic;
    let pa = abs(p - ia);
    let pb = abs(p - ib);
    let pc = abs(p - ic);
    if (pa <= pb && pa <= pc) {
        return a;
    }
    if (pb <= pc) {
        return b;
    }
    return c;
}

fn eval_pred(pred: u32, left: u32, up: u32, up_left: u32) -> u32 {
    if (pred == 1u) {
        return left;
    }
    if (pred == 2u) {
        return med_pred_u32(left, up, up_left);
    }
    return paeth_pred_u32(left, up, up_left);
}

fn read_raw_byte(base_word: u32, idx: u32) -> u32 {
    let w = raw_planes[base_word + (idx >> 2u)];
    return (w >> ((idx & 3u) * 8u)) & 0xffu;
}

fn read_out_byte(base_word: u32, idx: u32) -> u32 {
    let w = out_planes[base_word + (idx >> 2u)];
    return (w >> ((idx & 3u) * 8u)) & 0xffu;
}

fn write_out_byte_seq(base_word: u32, idx: u32, val: u32) {
    let w_idx = base_word + (idx >> 2u);
    let sh = (idx & 3u) * 8u;
    let cur = out_planes[w_idx];
    let cleared = cur & (~(0xffu << sh));
    out_planes[w_idx] = cleared | ((val & 0xffu) << sh);
}

@compute @workgroup_size(64)
fn atlas_unpredict(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid_v: vec3<u32>,
) {
    let job = wid.x;
    let lid = lid_v.x;
    let w = params.atlas_width;
    let h = params.atlas_height;
    let stride = params.plane_stride_words;
    if (w == 0u || h == 0u || stride == 0u) {
        return;
    }

    let is_pos = job < 3u;
    let plane_hi = select(job + 3u, job * 2u, is_pos);
    let plane_lo = plane_hi + 1u;
    let base_hi = plane_hi * stride;
    let base_lo = plane_lo * stride;
    let pred = get_predictor(plane_hi);

    // Fast path for RAW planes: fully parallel word copy.
    if (pred == 0u) {
        for (var i: u32 = lid; i < stride; i = i + 64u) {
            out_planes[base_hi + i] = raw_planes[base_hi + i];
            if (is_pos) {
                out_planes[base_lo + i] = raw_planes[base_lo + i];
            }
        }
        return;
    }

    // Fast wavefront path when row width is a multiple of 4 (all standard atlases).
    if ((w & 3u) == 0u) {
        let w4 = w >> 2u;
        let num_diag = h + w4 - 1u;

        if (is_pos) {
            for (var d: u32 = 0u; d < num_diag; d = d + 1u) {
                let r_min = select(0u, d - (w4 - 1u), d >= w4);
                let r_max = min(d, h - 1u);
                let diag_len = r_max - r_min + 1u;

                for (var t: u32 = lid; t < diag_len; t = t + 64u) {
                    let r = r_min + t;
                    let wc = d - r;
                    let w_off = r * w4 + wc;

                    let raw_hi_w = raw_planes[base_hi + w_off];
                    let raw_lo_w = raw_planes[base_lo + w_off];

                    var left: u32 = 0u;
                    if (wc > 0u) {
                        let lw_off = w_off - 1u;
                        left = (((out_planes[base_hi + lw_off] >> 24u) & 0xffu) << 8u)
                            | ((out_planes[base_lo + lw_off] >> 24u) & 0xffu);
                    }

                    var up_hi_w: u32 = 0u;
                    var up_lo_w: u32 = 0u;
                    var up_left: u32 = 0u;
                    if (r > 0u) {
                        let uw_off = w_off - w4;
                        up_hi_w = out_planes[base_hi + uw_off];
                        up_lo_w = out_planes[base_lo + uw_off];
                        if (wc > 0u) {
                            let ul_off = uw_off - 1u;
                            up_left = (((out_planes[base_hi + ul_off] >> 24u) & 0xffu) << 8u)
                                | ((out_planes[base_lo + ul_off] >> 24u) & 0xffu);
                        }
                    }

                    var out_hi_w: u32 = 0u;
                    var out_lo_w: u32 = 0u;
                    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
                        let sh = lane * 8u;
                        let z = (((raw_hi_w >> sh) & 0xffu) << 8u) | ((raw_lo_w >> sh) & 0xffu);
                        let delta = zigzag_decode_u16(z);
                        let up = (((up_hi_w >> sh) & 0xffu) << 8u) | ((up_lo_w >> sh) & 0xffu);

                        var p: u32 = 0u;
                        if (r == 0u) {
                            if (wc > 0u || lane > 0u) {
                                p = left;
                            }
                        } else if (wc == 0u && lane == 0u) {
                            p = up;
                        } else {
                            p = eval_pred(pred, left, up, up_left);
                        }

                        let val = (p + delta) & 0xffffu;
                        out_hi_w = out_hi_w | (((val >> 8u) & 0xffu) << sh);
                        out_lo_w = out_lo_w | ((val & 0xffu) << sh);
                        left = val;
                        up_left = up;
                    }

                    out_planes[base_hi + w_off] = out_hi_w;
                    out_planes[base_lo + w_off] = out_lo_w;
                }
                storageBarrier();
            }
        } else {
            for (var d: u32 = 0u; d < num_diag; d = d + 1u) {
                let r_min = select(0u, d - (w4 - 1u), d >= w4);
                let r_max = min(d, h - 1u);
                let diag_len = r_max - r_min + 1u;

                for (var t: u32 = lid; t < diag_len; t = t + 64u) {
                    let r = r_min + t;
                    let wc = d - r;
                    let w_off = r * w4 + wc;

                    let raw_w = raw_planes[base_hi + w_off];

                    var left: u32 = 0u;
                    if (wc > 0u) {
                        left = (out_planes[base_hi + w_off - 1u] >> 24u) & 0xffu;
                    }

                    var up_w: u32 = 0u;
                    var up_left: u32 = 0u;
                    if (r > 0u) {
                        let uw_off = w_off - w4;
                        up_w = out_planes[base_hi + uw_off];
                        if (wc > 0u) {
                            up_left = (out_planes[base_hi + uw_off - 1u] >> 24u) & 0xffu;
                        }
                    }

                    var out_w: u32 = 0u;
                    for (var lane: u32 = 0u; lane < 4u; lane = lane + 1u) {
                        let sh = lane * 8u;
                        let res = (raw_w >> sh) & 0xffu;
                        let up = (up_w >> sh) & 0xffu;

                        var p: u32 = 0u;
                        if (r == 0u) {
                            if (wc > 0u || lane > 0u) {
                                p = left;
                            }
                        } else if (wc == 0u && lane == 0u) {
                            p = up;
                        } else {
                            p = eval_pred(pred, left, up, up_left);
                        }

                        let val = (res + p) & 0xffu;
                        out_w = out_w | (val << sh);
                        left = val;
                        up_left = up;
                    }

                    out_planes[base_hi + w_off] = out_w;
                }
                storageBarrier();
            }
        }
    } else if (lid == 0u) {
        // Race-free sequential fallback for non-multiple-of-4 widths.
        if (is_pos) {
            for (var r: u32 = 0u; r < h; r = r + 1u) {
                var left: u32 = 0u;
                var up_left: u32 = 0u;
                for (var c: u32 = 0u; c < w; c = c + 1u) {
                    let idx = r * w + c;
                    let z = (read_raw_byte(base_hi, idx) << 8u) | read_raw_byte(base_lo, idx);
                    let delta = zigzag_decode_u16(z);
                    var up: u32 = 0u;
                    if (r > 0u) {
                        let uidx = idx - w;
                        up = (read_out_byte(base_hi, uidx) << 8u) | read_out_byte(base_lo, uidx);
                    }

                    var p: u32 = 0u;
                    if (r == 0u) {
                        if (c > 0u) {
                            p = left;
                        }
                    } else if (c == 0u) {
                        p = up;
                    } else {
                        p = eval_pred(pred, left, up, up_left);
                    }

                    let val = (p + delta) & 0xffffu;
                    write_out_byte_seq(base_hi, idx, (val >> 8u) & 0xffu);
                    write_out_byte_seq(base_lo, idx, val & 0xffu);
                    left = val;
                    up_left = up;
                }
            }
        } else {
            for (var r: u32 = 0u; r < h; r = r + 1u) {
                var left: u32 = 0u;
                var up_left: u32 = 0u;
                for (var c: u32 = 0u; c < w; c = c + 1u) {
                    let idx = r * w + c;
                    let res = read_raw_byte(base_hi, idx);
                    var up: u32 = 0u;
                    if (r > 0u) {
                        up = read_out_byte(base_hi, idx - w);
                    }

                    var p: u32 = 0u;
                    if (r == 0u) {
                        if (c > 0u) {
                            p = left;
                        }
                    } else if (c == 0u) {
                        p = up;
                    } else {
                        p = eval_pred(pred, left, up, up_left);
                    }

                    let val = (res + p) & 0xffu;
                    write_out_byte_seq(base_hi, idx, val);
                    left = val;
                    up_left = up;
                }
            }
        }
    }
}
