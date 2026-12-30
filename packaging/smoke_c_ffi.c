/*
 * C99 smoke test for libsub_windsplat.so.0 + sub_windsplat.h
 * Compile: cc -std=c99 -Wall -Wextra -Werror -pedantic smoke_c_ffi.c -I<inc> -L<lib> -Wl,-rpath,<lib> -lsub_windsplat
 * Run:     ./smoke_c_ffi [sample.wsp [expected_frame0.raw]]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "sub_windsplat.h"

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "smoke_c_ffi: failed to open %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

static int smoke_atlas_ffi(void) {
    /* Null safety checks. */
    sub_wsp_atlas_free(NULL);
    sub_wsp_atlas_options_default(NULL);

    SubWspAtlasInfo ainfo;
    memset(&ainfo, 0, sizeof(ainfo));
    if (sub_wsp_atlas_info(NULL, 72, &ainfo) != SUB_WSP_ERR_NULL_POINTER) {
        fprintf(stderr, "expected SUB_WSP_ERR_NULL_POINTER from sub_wsp_atlas_info(NULL, ...)\n");
        return 1;
    }
    const uint8_t bad_wsa[72] = {0};
    if (sub_wsp_atlas_info(bad_wsa, sizeof(bad_wsa), &ainfo) != SUB_WSP_ERR_CODEC) {
        fprintf(stderr, "expected SUB_WSP_ERR_CODEC for invalid WSA1 buffer\n");
        return 1;
    }

    /* Build 64 deterministic asymmetric 3DGS records and round-trip via C99 FFI. */
    SubWspAtlasGaussian input[64];
    memset(input, 0, sizeof(input));
    for (size_t i = 0; i < 64; ++i) {
        float t = (float)i / 63.0f;
        input[i].pos[0] = (t - 0.5f) * 3.0f + (float)((i % 3) == 0 ? 0.4f : -0.2f);
        input[i].pos[1] = (float)((int)(i % 8) - 4) * 0.35f;
        input[i].pos[2] = (float)((int)(i / 8) - 4) * 0.45f;
        input[i].scale[0] = -3.4f + 0.3f * t;
        input[i].scale[1] = -3.8f + 0.2f * t;
        input[i].scale[2] = -2.9f - 0.2f * t;
        input[i].rot[0] = 0.9238795f;
        input[i].rot[1] = (i % 3 == 0) ? 0.3826834f : 0.0f;
        input[i].rot[2] = (i % 3 == 1) ? 0.3826834f : 0.0f;
        input[i].rot[3] = (i % 3 == 2) ? 0.3826834f : 0.0f;
        input[i].opacity = 0.5f + 2.0f * t;
        input[i].sh_dc[0] = 0.2f + 0.6f * t;
        input[i].sh_dc[1] = 0.6f - 0.2f * t;
        input[i].sh_dc[2] = 0.3f + 0.3f * t;
        input[i].has_sh1 = 0;
    }

    SubWspAtlasOptions opts;
    sub_wsp_atlas_options_default(&opts);
    opts.retention_ratio = 1.0f;
    opts.plane_codec = SUB_WSP_ATLAS_CODEC_ZSTD;

    SubWspAtlasBuffer buf;
    memset(&buf, 0, sizeof(buf));
    if (sub_wsp_atlas_encode(input, 64, &opts, &buf) != SUB_WSP_OK || !buf.data || buf.len <= 72) {
        fprintf(stderr, "sub_wsp_atlas_encode failed: %s\n", sub_wsp_last_error());
        sub_wsp_atlas_free(&buf);
        return 1;
    }

    if (sub_wsp_atlas_info(buf.data, buf.len, &ainfo) != SUB_WSP_OK) {
        fprintf(stderr, "sub_wsp_atlas_info failed: %s\n", sub_wsp_last_error());
        sub_wsp_atlas_free(&buf);
        return 1;
    }
    if (ainfo.version != 1 || ainfo.splat_count != 64 || ainfo.pos_bits != 16 ||
        (ainfo.flags & SUB_WSP_ATLAS_FLAG_ZSTD_PLANES) == 0) {
        fprintf(stderr, "unexpected WSA1 info: ver=%u splats=%u bits=%u flags=%u\n",
                ainfo.version, ainfo.splat_count, ainfo.pos_bits, ainfo.flags);
        sub_wsp_atlas_free(&buf);
        return 1;
    }

    size_t needed = 0;
    if (sub_wsp_atlas_decode(buf.data, buf.len, NULL, 0, &needed) != SUB_WSP_ERR_BUFFER_TOO_SMALL ||
        needed != 64) {
        fprintf(stderr, "sub_wsp_atlas_decode size query failed (needed=%zu)\n", needed);
        sub_wsp_atlas_free(&buf);
        return 1;
    }

    SubWspAtlasGaussian out_z[64];
    SubWspAtlasGaussian out_r[64];
    size_t got_z = 0;
    size_t got_r = 0;
    if (sub_wsp_atlas_decode(buf.data, buf.len, out_z, 64, &got_z) != SUB_WSP_OK || got_z != 64) {
        fprintf(stderr, "sub_wsp_atlas_decode failed: %s\n", sub_wsp_last_error());
        sub_wsp_atlas_free(&buf);
        return 1;
    }
    if (sub_wsp_atlas_decode_ruzstd(buf.data, buf.len, out_r, 64, &got_r) != SUB_WSP_OK ||
        got_r != 64) {
        fprintf(stderr, "sub_wsp_atlas_decode_ruzstd failed: %s\n", sub_wsp_last_error());
        sub_wsp_atlas_free(&buf);
        return 1;
    }
    if (memcmp(out_z, out_r, sizeof(out_z)) != 0) {
        fprintf(stderr, "atlas zstd vs ruzstd decode mismatch\n");
        sub_wsp_atlas_free(&buf);
        return 1;
    }

    printf("atlas: WSA1 splats=%u grid=%ux%u encoded=%zu B (zstd+ruzstd parity OK)\n",
           ainfo.splat_count, ainfo.atlas_width, ainfo.atlas_height, buf.len);
    sub_wsp_atlas_free(&buf);
    if (buf.data != NULL || buf.len != 0) {
        fprintf(stderr, "sub_wsp_atlas_free did not zero buffer\n");
        return 1;
    }

    /* Progressive LOD (WSAP) C99 smoke: encode 3 layers, inspect, extract & decode Layer 0. */
    SubWspAtlasLodInfo lod_info;
    memset(&lod_info, 0, sizeof(lod_info));
    if (sub_wsp_atlas_lod_info(NULL, 32, &lod_info) != SUB_WSP_ERR_NULL_POINTER) {
        fprintf(stderr, "expected SUB_WSP_ERR_NULL_POINTER from sub_wsp_atlas_lod_info\n");
        return 1;
    }

    SubWspAtlasBuffer lod_buf;
    memset(&lod_buf, 0, sizeof(lod_buf));
    if (sub_wsp_atlas_lod_encode(input, 64, &opts, NULL, 0, &lod_buf) != SUB_WSP_OK ||
        !lod_buf.data || lod_buf.len <= 32) {
        fprintf(stderr, "sub_wsp_atlas_lod_encode failed: %s\n", sub_wsp_last_error());
        sub_wsp_atlas_free(&lod_buf);
        return 1;
    }
    if (sub_wsp_atlas_lod_info(lod_buf.data, lod_buf.len, &lod_info) != SUB_WSP_OK) {
        fprintf(stderr, "sub_wsp_atlas_lod_info failed: %s\n", sub_wsp_last_error());
        sub_wsp_atlas_free(&lod_buf);
        return 1;
    }
    if (lod_info.version != 1 || lod_info.layer_count != 3 || lod_info.total_splat_count != 64) {
        fprintf(stderr, "unexpected WSAP info: ver=%u layers=%u splats=%u\n",
                lod_info.version, lod_info.layer_count, lod_info.total_splat_count);
        sub_wsp_atlas_free(&lod_buf);
        return 1;
    }

    const uint8_t *l0_ptr = NULL;
    size_t l0_len = 0;
    if (sub_wsp_atlas_lod_extract_layer(lod_buf.data, lod_buf.len, 0, &l0_ptr, &l0_len) !=
            SUB_WSP_OK ||
        !l0_ptr || l0_len != (size_t)lod_info.layers[0].byte_len) {
        fprintf(stderr, "sub_wsp_atlas_lod_extract_layer(0) failed: %s\n", sub_wsp_last_error());
        sub_wsp_atlas_free(&lod_buf);
        return 1;
    }
    size_t l0_got = 0;
    if (sub_wsp_atlas_decode_ruzstd(l0_ptr, l0_len, out_r, 64, &l0_got) != SUB_WSP_OK ||
        l0_got != (size_t)lod_info.layers[0].splat_count) {
        fprintf(stderr, "WSAP layer 0 decode failed: %s\n", sub_wsp_last_error());
        sub_wsp_atlas_free(&lod_buf);
        return 1;
    }
    printf("atlas-lod: WSAP layers=%u total_splats=%u encoded=%zu B (layer0=%u splats, %zu B OK)\n",
           lod_info.layer_count, lod_info.total_splat_count, lod_buf.len,
           lod_info.layers[0].splat_count, l0_len);
    sub_wsp_atlas_free(&lod_buf);
    return 0;
}

int main(int argc, char **argv) {
    const char *ver = sub_wsp_version();
    if (!ver || strcmp(ver, SUB_WSP_VERSION_STRING) != 0) {
        fprintf(stderr, "version mismatch: got '%s', expected '%s'\n",
                ver ? ver : "(null)", SUB_WSP_VERSION_STRING);
        return 1;
    }
    printf("sub_wsp_version=%s\n", ver);

    /* Null safety and error reporting checks. */
    sub_wsp_close(NULL);

    if (sub_wsp_open_bytes(NULL, 16) != NULL) {
        fprintf(stderr, "expected NULL for NULL input\n");
        return 1;
    }
    const char *err = sub_wsp_last_error();
    if (!err || err[0] == '\0') {
        fprintf(stderr, "expected non-empty error after NULL open\n");
        return 1;
    }

    const uint8_t garbage[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    if (sub_wsp_open_bytes(garbage, sizeof(garbage)) != NULL) {
        fprintf(stderr, "expected NULL for garbage input\n");
        return 1;
    }

    SubWspStreamInfo info;
    if (sub_wsp_info(NULL, &info) != SUB_WSP_ERR_NULL_POINTER) {
        fprintf(stderr, "expected SUB_WSP_ERR_NULL_POINTER from sub_wsp_info(NULL, ...)\n");
        return 1;
    }

    if (smoke_atlas_ffi() != 0) {
        return 1;
    }

    if (argc < 2) {
        printf("smoke_c_ffi: basic API checks passed (no .wsp path supplied)\n");
        return 0;
    }

    size_t wsp_len = 0;
    uint8_t *wsp_bytes = read_file(argv[1], &wsp_len);
    if (!wsp_bytes) {
        return 1;
    }

    SubWspDecoder *dec_zstd = sub_wsp_open_bytes(wsp_bytes, wsp_len);
    if (!dec_zstd) {
        fprintf(stderr, "sub_wsp_open_bytes failed: %s\n", sub_wsp_last_error());
        free(wsp_bytes);
        return 1;
    }

    SubWspDecoder *dec_ru = sub_wsp_open_bytes_ruzstd(wsp_bytes, wsp_len);
    if (!dec_ru) {
        fprintf(stderr, "sub_wsp_open_bytes_ruzstd failed: %s\n", sub_wsp_last_error());
        sub_wsp_close(dec_zstd);
        free(wsp_bytes);
        return 1;
    }

    /* Stream buffer was copied internally; free it right away to verify ownership safety. */
    free(wsp_bytes);

    if (sub_wsp_info(dec_zstd, &info) != SUB_WSP_OK) {
        fprintf(stderr, "sub_wsp_info failed: %s\n", sub_wsp_last_error());
        sub_wsp_close(dec_zstd);
        sub_wsp_close(dec_ru);
        return 1;
    }
    if (info.drawing_count == 0 || (info.stride != 16 && info.stride != 32)) {
        fprintf(stderr, "unexpected stream info: drawings=%u stride=%u\n",
                info.drawing_count, info.stride);
        sub_wsp_close(dec_zstd);
        sub_wsp_close(dec_ru);
        return 1;
    }
    printf("stream: WSP%u drawings=%u stride=%u grid=%ux%u total_raw=%llu\n",
           info.format_version,
           info.drawing_count,
           info.stride,
           info.width,
           info.height,
           (unsigned long long)info.total_raw_bytes);

    if (sub_wsp_verify(dec_zstd) != SUB_WSP_OK) {
        fprintf(stderr, "sub_wsp_verify (zstd) failed: %s\n", sub_wsp_last_error());
        sub_wsp_close(dec_zstd);
        sub_wsp_close(dec_ru);
        return 1;
    }
    if (sub_wsp_verify(dec_ru) != SUB_WSP_OK) {
        fprintf(stderr, "sub_wsp_verify (ruzstd) failed: %s\n", sub_wsp_last_error());
        sub_wsp_close(dec_zstd);
        sub_wsp_close(dec_ru);
        return 1;
    }

    /* Decode every drawing via both backends and assert byte-exact parity. */
    for (uint32_t i = 0; i < info.drawing_count; ++i) {
        SubWspEntryInfo entry;
        if (sub_wsp_entry_info(dec_zstd, i, &entry) != SUB_WSP_OK) {
            fprintf(stderr, "sub_wsp_entry_info(%u) failed: %s\n", i, sub_wsp_last_error());
            sub_wsp_close(dec_zstd);
            sub_wsp_close(dec_ru);
            return 1;
        }

        uint32_t found = 0;
        if (sub_wsp_find_tick(dec_zstd, entry.frame, &found) != SUB_WSP_OK || found != i) {
            fprintf(stderr, "sub_wsp_find_tick(%u) mismatch: got %u\n", entry.frame, found);
            sub_wsp_close(dec_zstd);
            sub_wsp_close(dec_ru);
            return 1;
        }

        size_t queried = 0;
        if (sub_wsp_decode(dec_zstd, i, NULL, 0, &queried) != SUB_WSP_ERR_BUFFER_TOO_SMALL ||
            queried != (size_t)entry.decoded_bytes) {
            fprintf(stderr, "size query mismatch on drawing %u\n", i);
            sub_wsp_close(dec_zstd);
            sub_wsp_close(dec_ru);
            return 1;
        }

        uint8_t *buf_z = (uint8_t *)malloc(queried);
        uint8_t *buf_r = (uint8_t *)malloc(queried);
        if (!buf_z || !buf_r) {
            free(buf_z);
            free(buf_r);
            sub_wsp_close(dec_zstd);
            sub_wsp_close(dec_ru);
            return 1;
        }

        size_t len_z = 0;
        size_t len_r = 0;
        int32_t rc_z = sub_wsp_decode(dec_zstd, i, buf_z, queried, &len_z);
        int32_t rc_r = sub_wsp_decode(dec_ru, i, buf_r, queried, &len_r);
        if (rc_z != SUB_WSP_OK || rc_r != SUB_WSP_OK || len_z != queried || len_r != queried ||
            memcmp(buf_z, buf_r, queried) != 0) {
            fprintf(stderr, "decode mismatch on drawing %u (rc_z=%d rc_r=%d)\n", i, rc_z, rc_r);
            free(buf_z);
            free(buf_r);
            sub_wsp_close(dec_zstd);
            sub_wsp_close(dec_ru);
            return 1;
        }

        if (i == 0 && argc >= 3) {
            size_t exp_len = 0;
            uint8_t *exp = read_file(argv[2], &exp_len);
            if (!exp || exp_len != len_z || memcmp(exp, buf_z, exp_len) != 0) {
                fprintf(stderr, "frame 0 does not match expected raw file %s\n", argv[2]);
                free(exp);
                free(buf_z);
                free(buf_r);
                sub_wsp_close(dec_zstd);
                sub_wsp_close(dec_ru);
                return 1;
            }
            free(exp);
        }

        free(buf_z);
        free(buf_r);
    }

    sub_wsp_close(dec_zstd);
    sub_wsp_close(dec_ru);
    printf("smoke_c_ffi: PASS (%u drawings verified across zstd + ruzstd)\n", info.drawing_count);
    return 0;
}
