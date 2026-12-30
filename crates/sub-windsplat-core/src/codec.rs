use alloc::vec::Vec;

use crate::error::{check, Error, Result};

/// Maximum compressed size for a single Zstandard frame of `src_size` bytes.
///
/// Exact pure-integer equivalent of `ZSTD_COMPRESSBOUND(srcSize)`.
/// Returns `0` for inputs exceeding `ZSTD_MAX_INPUT_SIZE` (matching libzstd).
#[inline]
pub const fn zstd_compress_bound(src_size: usize) -> usize {
    #[cfg(target_pointer_width = "64")]
    const MAX_INPUT_SIZE: usize = 0xFF00_FF00_FF00_FF00;
    #[cfg(not(target_pointer_width = "64"))]
    const MAX_INPUT_SIZE: usize = 0xFF00_FF00;

    if src_size >= MAX_INPUT_SIZE {
        return 0;
    }
    src_size
        + (src_size >> 8)
        + if src_size < (128 << 10) {
            ((128 << 10) - src_size) >> 11
        } else {
            0
        }
}

/// Pluggable single-frame Zstandard decoder.
///
/// Implementations MUST enforce strict single-frame semantics:
/// - `src` must contain exactly one complete Zstandard frame with no trailing bytes.
/// - The frame header must declare a known `Frame_Content_Size == dst.len()`.
/// - Decompression must produce exactly `dst.len()` bytes.
pub trait FrameDecoder {
    /// Decompress a single Zstandard frame from `src` into `dst` (which is pre-sized to `raw`).
    fn decompress_exact(&mut self, src: &[u8], dst: &mut [u8]) -> Result<()>;

    /// Inspect the declared content size of a single Zstandard frame without decompressing.
    fn frame_content_size(&self, src: &[u8]) -> Result<u64>;
}

/// Pluggable single-frame Zstandard encoder.
pub trait FrameEncoder {
    /// Compress `src` at `level` and return the compressed byte count (reusing internal scratch).
    fn price(&mut self, src: &[u8], level: i32) -> Result<usize>;

    /// Compress `src` at `level` into a newly allocated single Zstandard frame.
    fn compress(&mut self, src: &[u8], level: i32) -> Result<Vec<u8>>;

    /// Maximum supported compression level (typically 22 for libzstd).
    fn max_level(&self) -> i32;
}

/// Parse the Zstandard frame header to verify the magic number and presence of
/// a known `Frame_Content_Size` (RFC 8878 Section 3.1.1.1).
pub fn parse_zstd_frame_content_size(src: &[u8]) -> Result<u64> {
    check(src.len() >= 5, "Zstd frame size")?;
    if src[0..4] != [0x28, 0xB5, 0x2F, 0xFD] {
        return Err(Error::Invalid("Zstd frame size"));
    }
    let desc = src[4];
    // RFC 8878 §3.1.1.1.1: Reserved_Bit (bit 3) must be zero.
    check((desc & 0x08) == 0, "Zstd frame size")?;
    let fcs_flag = desc >> 6;
    let single_segment = (desc & 0x20) != 0;
    let dict_id_flag = desc & 0x03;
    let dict_id_bytes: usize = match dict_id_flag {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        _ => unreachable!(),
    };
    let window_bytes: usize = usize::from(!single_segment);
    let fcs_bytes: usize = match fcs_flag {
        0 => usize::from(single_segment),
        1 => 2,
        2 => 4,
        3 => 8,
        _ => unreachable!(),
    };
    check(fcs_bytes > 0, "Zstd frame size")?;
    let fcs_off = 5 + window_bytes + dict_id_bytes;
    check(src.len() >= fcs_off + fcs_bytes, "Zstd frame size")?;
    let slice = &src[fcs_off..fcs_off + fcs_bytes];
    let size = match fcs_bytes {
        1 => u64::from(slice[0]),
        2 => u64::from(u16::from_le_bytes([slice[0], slice[1]])) + 256,
        4 => u64::from(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
        8 => u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]),
        _ => unreachable!(),
    };
    Ok(size)
}

/// Fast C `libzstd` backend via `zstd-safe`, reusing `CCtx` and `DCtx`.
#[cfg(feature = "zstd")]
pub struct ZstdCodec {
    cctx: zstd_safe::CCtx<'static>,
    dctx: zstd_safe::DCtx<'static>,
    scratch: Vec<u8>,
}

#[cfg(feature = "zstd")]
impl ZstdCodec {
    /// Create a new `ZstdCodec` with reusable compression and decompression contexts.
    pub fn new() -> Result<Self> {
        let cctx = zstd_safe::CCtx::try_create()
            .ok_or(Error::Invalid("Missing compression context"))?;
        let dctx = zstd_safe::DCtx::try_create()
            .ok_or(Error::Invalid("Missing decompression context"))?;
        Ok(Self {
            cctx,
            dctx,
            scratch: Vec::new(),
        })
    }

    /// Return the underlying `libzstd` version string.
    pub fn version_string() -> &'static str {
        zstd_safe::version_string()
    }
}

#[cfg(feature = "zstd")]
impl Default for ZstdCodec {
    fn default() -> Self {
        Self::new().expect("failed to create Zstd contexts")
    }
}

#[cfg(feature = "zstd")]
impl FrameDecoder for ZstdCodec {
    fn decompress_exact(&mut self, src: &[u8], dst: &mut [u8]) -> Result<()> {
        // Reject skippable frames and enforce RFC 8878 standard Zstd frame magic consistently.
        check(
            src.len() >= 4 && src[0..4] == [0x28, 0xB5, 0x2F, 0xFD],
            "Zstd frame size",
        )?;
        let content_size = zstd_safe::get_frame_content_size(src)
            .map_err(|_| Error::Invalid("Zstd frame size"))?
            .ok_or(Error::Invalid("Zstd frame size"))?;
        let compressed_size = zstd_safe::find_frame_compressed_size(src)
            .map_err(|_| Error::Invalid("Zstd frame size"))?;
        check(
            content_size == dst.len() as u64 && compressed_size == src.len(),
            "Zstd frame size",
        )?;
        let written = self
            .dctx
            .decompress(dst, src)
            .map_err(|_| Error::Invalid("Invalid Zstd packet"))?;
        check(written == dst.len(), "Invalid Zstd packet")?;
        Ok(())
    }

    fn frame_content_size(&self, src: &[u8]) -> Result<u64> {
        check(
            src.len() >= 4 && src[0..4] == [0x28, 0xB5, 0x2F, 0xFD],
            "Zstd frame size",
        )?;
        zstd_safe::get_frame_content_size(src)
            .map_err(|_| Error::Invalid("Zstd frame size"))?
            .ok_or(Error::Invalid("Zstd frame size"))
    }
}

#[cfg(feature = "zstd")]
impl FrameEncoder for ZstdCodec {
    fn price(&mut self, src: &[u8], level: i32) -> Result<usize> {
        let bound = zstd_safe::compress_bound(src.len());
        if self.scratch.len() < bound {
            self.scratch.resize(bound, 0);
        }
        let n = self
            .cctx
            .compress(&mut self.scratch[..bound], src, level)
            .map_err(|_| Error::Invalid("Compression failed"))?;
        Ok(n)
    }

    fn compress(&mut self, src: &[u8], level: i32) -> Result<Vec<u8>> {
        let n = self.price(src, level)?;
        Ok(self.scratch[..n].to_vec())
    }

    fn max_level(&self) -> i32 {
        zstd_safe::max_c_level()
    }
}

/// Pure-Rust `#![no_std]` + `alloc` Zstandard decoder backed by `ruzstd`.
#[cfg(feature = "ruzstd")]
pub struct RuzstdDecoder {
    decoder: ruzstd::decoding::FrameDecoder,
}

#[cfg(feature = "ruzstd")]
impl RuzstdDecoder {
    /// Create a new reusable `RuzstdDecoder`.
    pub fn new() -> Self {
        Self {
            decoder: ruzstd::decoding::FrameDecoder::new(),
        }
    }
}

#[cfg(feature = "ruzstd")]
impl Default for RuzstdDecoder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "ruzstd")]
impl FrameDecoder for RuzstdDecoder {
    fn decompress_exact(&mut self, src: &[u8], dst: &mut [u8]) -> Result<()> {
        use ruzstd::decoding::BlockDecodingStrategy;
        use ruzstd::io::Read;

        let expected = parse_zstd_frame_content_size(src)?;
        check(expected == dst.len() as u64, "Zstd frame size")?;

        // Cap window allocation proportional to declared frame content size (max 32 MiB)
        // to prevent untrusted tiny frames from requesting a 128 MiB window.
        let max_win = (dst.len() as u64)
            .checked_next_power_of_two()
            .unwrap_or(32 * 1024 * 1024)
            .clamp(1024, 32 * 1024 * 1024);
        self.decoder.set_max_window_size(max_win);

        let mut input = src;
        self.decoder
            .reset(&mut input)
            .map_err(|_| Error::Invalid("Zstd frame size"))?;
        check(
            self.decoder.content_size() == dst.len() as u64,
            "Zstd frame size",
        )?;

        let mut out_pos = 0usize;
        while !self.decoder.is_finished() {
            let prev_in = input.len();
            let prev_out = out_pos;
            self.decoder
                .decode_blocks(&mut input, BlockDecodingStrategy::UptoBytes(1024 * 1024))
                .map_err(|_| Error::Invalid("Invalid Zstd packet"))?;
            let n = self
                .decoder
                .read(&mut dst[out_pos..])
                .map_err(|_| Error::Invalid("Invalid Zstd packet"))?;
            out_pos += n;
            check(self.decoder.can_collect() == 0, "Invalid Zstd packet")?;
            if !self.decoder.is_finished() && input.len() == prev_in && out_pos == prev_out {
                return Err(Error::Invalid("Invalid Zstd packet"));
            }
        }

        // Verify optional content checksum if present.
        if let Some(expected_crc) = self.decoder.get_checksum_from_data() {
            if let Some(actual_crc) = self.decoder.get_calculated_checksum() {
                check(expected_crc == actual_crc, "Invalid Zstd packet")?;
            }
        }

        // Strict single-frame check: no trailing bytes and exact decoded length.
        check(input.is_empty(), "Zstd frame size")?;
        check(out_pos == dst.len(), "Invalid Zstd packet")?;
        Ok(())
    }

    fn frame_content_size(&self, src: &[u8]) -> Result<u64> {
        parse_zstd_frame_content_size(src)
    }
}
