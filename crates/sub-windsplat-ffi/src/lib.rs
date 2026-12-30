//! Panic-safe C99 FFI bindings for `sub-windsplat-core`.

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

#[cfg(feature = "ruzstd")]
use sub_windsplat_core::RuzstdDecoder;
#[cfg(feature = "zstd")]
use sub_windsplat_core::ZstdCodec;
#[cfg(any(feature = "zstd", feature = "ruzstd"))]
use sub_windsplat_core::Decoder;
use sub_windsplat_core::{Entry, Options, Result as WspResult};

/// Operation succeeded.
pub const SUB_WSP_OK: i32 = 0;
/// A required pointer argument was NULL.
pub const SUB_WSP_ERR_NULL_POINTER: i32 = -1;
/// An argument value (index, buffer length, overlapping pointers, etc.) was invalid.
pub const SUB_WSP_ERR_INVALID_ARG: i32 = -2;
/// The caller-supplied output buffer was smaller than the decoded drawing size.
pub const SUB_WSP_ERR_BUFFER_TOO_SMALL: i32 = -3;
/// Stream parsing, decompression, or checksum verification failed.
pub const SUB_WSP_ERR_CODEC: i32 = -4;
/// Requested backend or feature was not compiled into this library.
pub const SUB_WSP_ERR_UNSUPPORTED: i32 = -5;
/// An internal Rust panic was caught at the FFI boundary.
pub const SUB_WSP_ERR_PANIC: i32 = -6;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_FALLBACK_CSTR: &[u8] = b"internal panic\0";

enum LastError {
    None,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<LastError> = const { RefCell::new(LastError::None) };
}

fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = LastError::None;
        }
    });
}

fn set_static_error(msg: &'static [u8]) {
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = LastError::Static(msg);
        }
    });
}

fn set_last_error(msg: impl Into<String>) {
    let mut s = msg.into();
    if s.as_bytes().contains(&0) {
        s = s.replace('\0', " ");
    }
    let val = match CString::new(s) {
        Ok(cstr) => LastError::Owned(cstr),
        Err(_) => LastError::Static(b"SubWindSplat FFI error\0"),
    };
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut() {
            *guard = val;
        }
    });
}

/// Record a caught panic payload without ever panicking or aborting across the FFI boundary.
fn record_panic(payload: Box<dyn std::any::Any + Send>) {
    set_static_error(PANIC_FALLBACK_CSTR);
    let _ = catch_unwind(AssertUnwindSafe(move || {
        let msg = if let Some(s) = payload.downcast_ref::<&str>() {
            format!("internal panic: {s}")
        } else if let Some(s) = payload.downcast_ref::<String>() {
            format!("internal panic: {s}")
        } else {
            "internal panic".to_string()
        };
        set_last_error(msg);
        drop(payload);
    }));
}

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

/// Container-level stream metadata matching `SubWspStreamInfo` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubWspStreamInfo {
    pub format_version: u32,
    pub drawing_count: u32,
    pub stride: u32,
    pub width: u32,
    pub height: u32,
    pub fps_num: u32,
    pub fps_den: u32,
    pub group: u32,
    pub key_count: u32,
    pub spatial_count: u32,
    pub total_raw_bytes: u64,
    pub max_frame_bytes: u64,
}

/// Per-drawing directory metadata matching `SubWspEntryInfo` in `sub_windsplat.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubWspEntryInfo {
    pub frame: u32,
    pub hold: u32,
    pub lens: [f32; 4],
    pub record_count: u32,
    pub decoded_bytes: u32,
    pub key_index: u32,
    pub packet_bytes: u32,
    pub packet_offset: u64,
    pub raw_bytes: u32,
    pub decoded_crc: u32,
    pub packet_crc: u32,
    pub coding: u32,
    pub spatial: u8,
    pub lattice: u8,
    pub _reserved: [u8; 6],
}

enum InnerDecoder {
    #[cfg(feature = "zstd")]
    Zstd(Box<Decoder<Vec<u8>, ZstdCodec>>),
    #[cfg(feature = "ruzstd")]
    Ruzstd(Box<Decoder<Vec<u8>, RuzstdDecoder>>),
}

impl InnerDecoder {
    fn version(&self) -> u32 {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref d) => d.version(),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref d) => d.version(),
        }
    }

    fn options(&self) -> &Options {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref d) => d.options(),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref d) => d.options(),
        }
    }

    fn index(&self) -> &[Entry] {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref d) => d.index(),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref d) => d.index(),
        }
    }

    #[cfg_attr(all(not(feature = "zstd"), not(feature = "ruzstd")), allow(unused_variables))]
    fn find(&self, tick: u32) -> WspResult<usize> {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref d) => d.find(tick),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref d) => d.find(tick),
        }
    }

    #[cfg_attr(all(not(feature = "zstd"), not(feature = "ruzstd")), allow(unused_variables))]
    fn decode(&mut self, index: usize) -> WspResult<&[u8]> {
        match *self {
            #[cfg(feature = "zstd")]
            Self::Zstd(ref mut d) => d.decode(index),
            #[cfg(feature = "ruzstd")]
            Self::Ruzstd(ref mut d) => d.decode(index),
        }
    }
}

/// Opaque WindSplat decoder handle exposed to C callers.
pub struct SubWspDecoder {
    inner: InnerDecoder,
}

unsafe fn copy_input_bytes(data: *const u8, len: usize) -> Result<Vec<u8>, &'static str> {
    if data.is_null() {
        return Err("null data pointer");
    }
    if len == 0 {
        return Err("empty stream buffer");
    }
    if len > isize::MAX as usize {
        return Err("stream length exceeds addressable range");
    }
    // SAFETY: Caller guarantees `data` points to `len` readable bytes for the duration of this call.
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    Ok(slice.to_vec())
}

/// Return the static NUL-terminated library version string (e.g. `"0.6.2"`).
///
/// Does not modify `sub_wsp_last_error()`.
#[no_mangle]
pub extern "C" fn sub_wsp_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast::<c_char>()
}

/// Return the thread-local NUL-terminated error message from the last failed call on this thread,
/// or `""` if no error is recorded.
#[no_mangle]
pub extern "C" fn sub_wsp_last_error() -> *const c_char {
    let res = catch_unwind(|| {
        LAST_ERROR
            .try_with(|slot| match slot.try_borrow() {
                Ok(guard) => match &*guard {
                    LastError::None => EMPTY_CSTR.as_ptr().cast::<c_char>(),
                    LastError::Static(bytes) => bytes.as_ptr().cast::<c_char>(),
                    LastError::Owned(cstr) => cstr.as_ptr(),
                },
                Err(_) => EMPTY_CSTR.as_ptr().cast::<c_char>(),
            })
            .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast::<c_char>())
    });
    match res {
        Ok(ptr) => ptr,
        Err(payload) => {
            record_panic(payload);
            PANIC_FALLBACK_CSTR.as_ptr().cast::<c_char>()
        }
    }
}

/// Open a WindSplat stream from an in-memory buffer using the default Zstd backend.
///
/// # Safety
/// If `data` is non-null, it must point to at least `len` readable bytes for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_open_bytes(data: *const u8, len: usize) -> *mut SubWspDecoder {
    let res = catch_unwind(|| {
        clear_last_error();
        let owned = match unsafe { copy_input_bytes(data, len) } {
            Ok(v) => v,
            Err(msg) => {
                set_last_error(msg);
                return ptr::null_mut();
            }
        };

        #[cfg(feature = "zstd")]
        {
            let codec = match ZstdCodec::new() {
                Ok(c) => c,
                Err(e) => {
                    set_last_error(e.to_string());
                    return ptr::null_mut();
                }
            };
            match Decoder::new(owned, codec) {
                Ok(dec) => Box::into_raw(Box::new(SubWspDecoder {
                    inner: InnerDecoder::Zstd(Box::new(dec)),
                })),
                Err(e) => {
                    set_last_error(e.to_string());
                    ptr::null_mut()
                }
            }
        }

        #[cfg(all(not(feature = "zstd"), feature = "ruzstd"))]
        {
            match Decoder::new(owned, RuzstdDecoder::new()) {
                Ok(dec) => Box::into_raw(Box::new(SubWspDecoder {
                    inner: InnerDecoder::Ruzstd(Box::new(dec)),
                })),
                Err(e) => {
                    set_last_error(e.to_string());
                    ptr::null_mut()
                }
            }
        }

        #[cfg(all(not(feature = "zstd"), not(feature = "ruzstd")))]
        {
            let _ = owned;
            set_last_error("no Zstd decoder backend enabled at compile time");
            ptr::null_mut()
        }
    });

    match res {
        Ok(ptr) => ptr,
        Err(payload) => {
            record_panic(payload);
            ptr::null_mut()
        }
    }
}

/// Open a WindSplat stream from an in-memory buffer using the pure-Rust `ruzstd` backend.
///
/// # Safety
/// If `data` is non-null, it must point to at least `len` readable bytes for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_open_bytes_ruzstd(
    data: *const u8,
    len: usize,
) -> *mut SubWspDecoder {
    let res = catch_unwind(|| {
        clear_last_error();
        let owned = match unsafe { copy_input_bytes(data, len) } {
            Ok(v) => v,
            Err(msg) => {
                set_last_error(msg);
                return ptr::null_mut();
            }
        };

        #[cfg(feature = "ruzstd")]
        {
            match Decoder::new(owned, RuzstdDecoder::new()) {
                Ok(dec) => Box::into_raw(Box::new(SubWspDecoder {
                    inner: InnerDecoder::Ruzstd(Box::new(dec)),
                })),
                Err(e) => {
                    set_last_error(e.to_string());
                    ptr::null_mut()
                }
            }
        }

        #[cfg(not(feature = "ruzstd"))]
        {
            let _ = owned;
            set_last_error("ruzstd backend not enabled at compile time");
            ptr::null_mut()
        }
    });

    match res {
        Ok(ptr) => ptr,
        Err(payload) => {
            record_panic(payload);
            ptr::null_mut()
        }
    }
}

/// Populate container-level stream metadata into `*out_info`.
///
/// # Safety
/// `decoder` must be a valid live handle returned by `sub_wsp_open_bytes*` (or NULL).
/// `out_info` must be properly aligned and writable for `SubWspStreamInfo` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_info(
    decoder: *const SubWspDecoder,
    out_info: *mut SubWspStreamInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() || out_info.is_null() {
            set_last_error("null pointer passed to sub_wsp_info");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        // SAFETY: Both pointers are non-null and caller-owned for this call.
        let dec = unsafe { &*decoder };
        let opts = dec.inner.options();
        let index = dec.inner.index();

        let mut key_count = 0u32;
        let mut spatial_count = 0u32;
        let mut total_raw_bytes = 0u64;
        let mut max_frame_bytes = 0u64;

        for (i, entry) in index.iter().enumerate() {
            if entry.key as usize == i {
                key_count += 1;
            }
            if entry.spatial {
                spatial_count += 1;
            }
            let frame_bytes = u64::from(entry.count) * u64::from(opts.stride);
            total_raw_bytes = total_raw_bytes.saturating_add(frame_bytes);
            if frame_bytes > max_frame_bytes {
                max_frame_bytes = frame_bytes;
            }
        }

        let info = SubWspStreamInfo {
            format_version: dec.inner.version(),
            drawing_count: index.len() as u32,
            stride: opts.stride,
            width: opts.width,
            height: opts.height,
            fps_num: opts.fps_num,
            fps_den: opts.fps_den,
            group: opts.group,
            key_count,
            spatial_count,
            total_raw_bytes,
            max_frame_bytes,
        };

        // SAFETY: `out_info` is non-null and aligned for `SubWspStreamInfo`.
        unsafe {
            out_info.write(info);
        }
        SUB_WSP_OK
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Populate directory metadata for drawing `index` into `*out_entry`.
///
/// # Safety
/// `decoder` must be a valid live handle returned by `sub_wsp_open_bytes*` (or NULL).
/// `out_entry` must be properly aligned and writable for `SubWspEntryInfo` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_entry_info(
    decoder: *const SubWspDecoder,
    index: u32,
    out_entry: *mut SubWspEntryInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() || out_entry.is_null() {
            set_last_error("null pointer passed to sub_wsp_entry_info");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        // SAFETY: `decoder` is non-null and valid for the duration of this call.
        let dec = unsafe { &*decoder };
        let Some(entry) = dec.inner.index().get(index as usize) else {
            set_last_error("drawing index out of range");
            return SUB_WSP_ERR_INVALID_ARG;
        };
        let stride = dec.inner.options().stride;
        let decoded_bytes = entry.count.saturating_mul(stride);

        let info = SubWspEntryInfo {
            frame: entry.timing.frame,
            hold: entry.timing.hold,
            lens: entry.timing.lens,
            record_count: entry.count,
            decoded_bytes,
            key_index: entry.key,
            packet_bytes: entry.bytes,
            packet_offset: entry.offset,
            raw_bytes: entry.raw,
            decoded_crc: entry.crc,
            packet_crc: entry.packet_crc,
            coding: entry.coding,
            spatial: u8::from(entry.spatial),
            lattice: u8::from(entry.lattice),
            _reserved: [0; 6],
        };

        // SAFETY: `out_entry` is non-null and aligned for `SubWspEntryInfo`.
        unsafe {
            out_entry.write(info);
        }
        SUB_WSP_OK
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Locate the drawing index covering absolute timeline `tick` (including holds).
///
/// # Safety
/// `decoder` must be a valid live handle returned by `sub_wsp_open_bytes*` (or NULL).
/// `out_index` must be properly aligned and writable for `u32` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_find_tick(
    decoder: *const SubWspDecoder,
    tick: u32,
    out_index: *mut u32,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() || out_index.is_null() {
            set_last_error("null pointer passed to sub_wsp_find_tick");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        // SAFETY: `decoder` is non-null and valid for the duration of this call.
        let dec = unsafe { &*decoder };
        match dec.inner.find(tick) {
            Ok(idx) => {
                // SAFETY: `out_index` is non-null and writable.
                unsafe {
                    out_index.write(idx as u32);
                }
                SUB_WSP_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                SUB_WSP_ERR_INVALID_ARG
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Decode drawing `index` into caller-supplied `out_buf` (capacity `out_cap`).
///
/// # Safety
/// - `decoder` must be a valid live, exclusively accessed handle returned by `sub_wsp_open_bytes*` (or NULL).
/// - If `out_buf` is non-null, it must point to at least `out_cap` writable bytes.
/// - If `out_len` is non-null, it must be properly aligned and writable for `usize`, and must not overlap `out_buf[..out_cap]`.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_decode(
    decoder: *mut SubWspDecoder,
    index: u32,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() {
            set_last_error("null decoder pointer");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if out_buf.is_null() && out_cap > 0 {
            set_last_error("null output buffer with non-zero capacity");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        if out_cap > isize::MAX as usize {
            set_last_error("output buffer capacity exceeds addressable range");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if !out_buf.is_null() && (out_buf as usize).checked_add(out_cap).is_none() {
            set_last_error("output buffer range overflows address space");
            return SUB_WSP_ERR_INVALID_ARG;
        }
        if !out_buf.is_null()
            && !out_len.is_null()
            && ranges_overlap(
                out_buf as usize,
                out_cap,
                out_len as usize,
                std::mem::size_of::<usize>(),
            )
        {
            set_last_error("out_buf and out_len must not overlap");
            return SUB_WSP_ERR_INVALID_ARG;
        }

        // SAFETY: `decoder` is non-null and exclusively borrowed for this call.
        let dec = unsafe { &mut *decoder };
        let Some(entry) = dec.inner.index().get(index as usize).copied() else {
            set_last_error("drawing index out of range");
            return SUB_WSP_ERR_INVALID_ARG;
        };

        let expected = (entry.count as usize).saturating_mul(dec.inner.options().stride as usize);
        if !out_len.is_null() {
            // SAFETY: `out_len` is non-null, aligned, and disjoint from `out_buf`.
            unsafe {
                out_len.write(expected);
            }
        }
        if out_buf.is_null() || out_cap < expected {
            set_last_error(format!(
                "output buffer too small: need {expected} bytes, got {out_cap}"
            ));
            return SUB_WSP_ERR_BUFFER_TOO_SMALL;
        }

        match dec.inner.decode(index as usize) {
            Ok(bytes) => {
                if !out_len.is_null() {
                    // SAFETY: `out_len` is non-null, aligned, and disjoint from `out_buf`.
                    unsafe {
                        out_len.write(bytes.len());
                    }
                }
                if out_cap < bytes.len() {
                    set_last_error(format!(
                        "output buffer too small: need {} bytes, got {out_cap}",
                        bytes.len()
                    ));
                    return SUB_WSP_ERR_BUFFER_TOO_SMALL;
                }
                if !bytes.is_empty() {
                    // SAFETY: `out_buf` is non-null with at least `bytes.len()` writable bytes,
                    // disjoint from `out_len` and from the decoder's internal Vec buffer.
                    unsafe {
                        ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
                    }
                }
                SUB_WSP_OK
            }
            Err(e) => {
                set_last_error(e.to_string());
                SUB_WSP_ERR_CODEC
            }
        }
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Decode and CRC-verify every drawing in the stream.
///
/// # Safety
/// `decoder` must be a valid live, exclusively accessed handle returned by `sub_wsp_open_bytes*` (or NULL).
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_verify(decoder: *mut SubWspDecoder) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if decoder.is_null() {
            set_last_error("null decoder pointer");
            return SUB_WSP_ERR_NULL_POINTER;
        }
        // SAFETY: `decoder` is non-null and exclusively borrowed for this call.
        let dec = unsafe { &mut *decoder };
        let count = dec.inner.index().len();
        for i in 0..count {
            if let Err(e) = dec.inner.decode(i) {
                set_last_error(format!("drawing {i}: {e}"));
                return SUB_WSP_ERR_CODEC;
            }
        }
        SUB_WSP_OK
    }));

    match res {
        Ok(code) => code,
        Err(payload) => {
            record_panic(payload);
            SUB_WSP_ERR_PANIC
        }
    }
}

/// Free a decoder handle previously returned by `sub_wsp_open_bytes*`.
/// Passing NULL is a safe no-op. Does not clear `sub_wsp_last_error()`.
///
/// # Safety
/// If `decoder` is non-null, it must be a live handle returned by `sub_wsp_open_bytes*`
/// that has not already been closed, and must not be used again after this call.
#[no_mangle]
pub unsafe extern "C" fn sub_wsp_close(decoder: *mut SubWspDecoder) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !decoder.is_null() {
            // SAFETY: `decoder` was allocated via `Box::into_raw` by `sub_wsp_open_bytes*`.
            unsafe {
                drop(Box::from_raw(decoder));
            }
        }
    }));
}
