/*
 * SubWindSplat C99 FFI header
 * Copyright (c) 2026 Sub-Net e.U. and SubWindSplat contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef SUB_WINDSPLAT_H
#define SUB_WINDSPLAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SUB_WSP_VERSION_MAJOR 0
#define SUB_WSP_VERSION_MINOR 6
#define SUB_WSP_VERSION_PATCH 2
#define SUB_WSP_VERSION_STRING "0.6.2"

/* Return codes for functions returning int32_t. */
#define SUB_WSP_OK 0
#define SUB_WSP_ERR_NULL_POINTER -1
#define SUB_WSP_ERR_INVALID_ARG -2
#define SUB_WSP_ERR_BUFFER_TOO_SMALL -3
#define SUB_WSP_ERR_CODEC -4
#define SUB_WSP_ERR_UNSUPPORTED -5
#define SUB_WSP_ERR_PANIC -6

/*
 * Opaque WindSplat stream decoder handle.
 *
 * Thread safety: a single SubWspDecoder handle is NOT thread-safe for
 * concurrent mutation; serialize calls taking the same handle (or use one
 * handle per thread). Handles must be released exactly once via sub_wsp_close().
 */
typedef struct SubWspDecoder SubWspDecoder;

/* Container-level stream metadata. */
typedef struct SubWspStreamInfo {
    uint32_t format_version;  /* Container version (2..=6) */
    uint32_t drawing_count;   /* Number of drawings in the stream */
    uint32_t stride;          /* Bytes per splat record (16 or 32) */
    uint32_t width;           /* Registration grid width */
    uint32_t height;          /* Registration grid height */
    uint32_t fps_num;         /* Timeline ticks per second numerator */
    uint32_t fps_den;         /* Timeline ticks per second denominator */
    uint32_t group;           /* Max drawings per keyframe group */
    uint32_t key_count;       /* Number of keyframe drawings */
    uint32_t spatial_count;   /* Number of spatially registered drawings */
    uint64_t total_raw_bytes; /* Sum of decoded bytes across all drawings */
    uint64_t max_frame_bytes; /* Largest single drawing size in bytes */
} SubWspStreamInfo;

/* Directory metadata for a single drawing entry. */
typedef struct SubWspEntryInfo {
    uint32_t frame;         /* Timeline start tick */
    uint32_t hold;          /* Timeline hold duration in ticks */
    float    lens[4];       /* Camera lens metadata */
    uint32_t record_count;  /* Number of splat records in this drawing */
    uint32_t decoded_bytes; /* record_count * stride */
    uint32_t key_index;     /* Index of keyframe drawing for this entry */
    uint32_t packet_bytes;  /* Compressed packet size in bytes */
    uint64_t packet_offset; /* Byte offset of compressed packet in stream */
    uint32_t raw_bytes;     /* Decompressed packet payload size in bytes */
    uint32_t decoded_crc;   /* Expected IEEE CRC-32 of decoded record bytes */
    uint32_t packet_crc;    /* Expected IEEE CRC-32 of compressed packet */
    uint32_t coding;        /* WSP coding flags bitmask */
    uint8_t  spatial;       /* Non-zero if spatially registered */
    uint8_t  lattice;       /* Non-zero if WSP3+ lattice encoded */
    uint8_t  _reserved[6];  /* Reserved zero bytes for 8-byte alignment */
} SubWspEntryInfo;

/*
 * Return the static NUL-terminated library version string (e.g. "0.6.2").
 * Does not modify sub_wsp_last_error().
 */
const char *sub_wsp_version(void);

/*
 * Return a thread-local NUL-terminated error message from the last failed
 * call on the calling thread, or "" if the most recent fallible call succeeded.
 *
 * The returned pointer remains valid until the next fallible sub_wsp_* call on
 * the same thread. sub_wsp_version() and sub_wsp_close() preserve the recorded
 * error so callers may close handles before inspecting sub_wsp_last_error().
 */
const char *sub_wsp_last_error(void);

/*
 * Open a WindSplat stream from an in-memory byte buffer using the default
 * Zstd backend (libzstd when enabled, otherwise pure-Rust ruzstd).
 *
 * Preconditions: `data` must be non-NULL and readable for `len` bytes during
 * the call. The input buffer is copied internally and may be freed by the
 * caller immediately after this function returns.
 * Returns NULL on error (inspect sub_wsp_last_error()).
 */
SubWspDecoder *sub_wsp_open_bytes(const uint8_t *data, size_t len);

/*
 * Open a WindSplat stream from an in-memory byte buffer using the pure-Rust
 * ruzstd decoder backend.
 *
 * Preconditions: `data` must be non-NULL and readable for `len` bytes during
 * the call. The input buffer is copied internally and may be freed by the
 * caller immediately after this function returns.
 * Returns NULL on error or if the library was built without ruzstd support.
 */
SubWspDecoder *sub_wsp_open_bytes_ruzstd(const uint8_t *data, size_t len);

/*
 * Query container-level stream metadata.
 * Preconditions: `decoder` must be a live handle; `out_info` must be a valid
 * writable pointer to SubWspStreamInfo.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_info(const SubWspDecoder *decoder, SubWspStreamInfo *out_info);

/*
 * Query directory metadata for drawing `index` (0 <= index < drawing_count).
 * Preconditions: `decoder` must be a live handle; `out_entry` must be a valid
 * writable pointer to SubWspEntryInfo.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_entry_info(
    const SubWspDecoder *decoder,
    uint32_t index,
    SubWspEntryInfo *out_entry
);

/*
 * Locate the drawing index covering absolute timeline `tick` (including holds).
 * Preconditions: `decoder` must be a live handle; `out_index` must be a valid
 * writable pointer to uint32_t.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_find_tick(
    const SubWspDecoder *decoder,
    uint32_t tick,
    uint32_t *out_index
);

/*
 * Decode drawing `index` into caller-provided `out_buf` of capacity `out_cap`.
 *
 * Preconditions:
 * - `decoder` must be a live, exclusively accessed handle.
 * - If `out_buf` is non-NULL, it must be writable for `out_cap` bytes.
 * - If `out_len` is non-NULL, it must be writable for `size_t` and must NOT
 *   overlap `out_buf[0..out_cap]` (overlap returns SUB_WSP_ERR_INVALID_ARG).
 *
 * If `out_len` is non-NULL, `*out_len` receives the exact byte length of the
 * decoded drawing (even when SUB_WSP_ERR_BUFFER_TOO_SMALL is returned, allowing
 * a size query by passing `out_buf = NULL, out_cap = 0, out_len = &needed`).
 *
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_decode(
    SubWspDecoder *decoder,
    uint32_t index,
    uint8_t *out_buf,
    size_t out_cap,
    size_t *out_len
);

/*
 * Decode and verify CRC-32 checksums for every drawing in the stream.
 * Preconditions: `decoder` must be a live, exclusively accessed handle.
 * Returns SUB_WSP_OK on success or a negative SUB_WSP_ERR_* code on error.
 */
int32_t sub_wsp_verify(SubWspDecoder *decoder);

/*
 * Close and free a decoder handle. Passing NULL is a safe no-op.
 * Preconditions: if non-NULL, `decoder` must be a live handle returned by
 * sub_wsp_open_bytes*() and must not be closed twice or accessed afterward.
 * Preserves sub_wsp_last_error().
 */
void sub_wsp_close(SubWspDecoder *decoder);

#ifdef __cplusplus
}
#endif

#endif /* SUB_WINDSPLAT_H */
