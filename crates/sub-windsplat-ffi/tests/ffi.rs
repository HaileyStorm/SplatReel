#![cfg(feature = "zstd")]

use std::ffi::CStr;
use std::io::Cursor;
use std::ptr;

use sub_windsplat::{
    sub_wsp_close, sub_wsp_decode, sub_wsp_entry_info, sub_wsp_find_tick, sub_wsp_info,
    sub_wsp_last_error, sub_wsp_open_bytes, sub_wsp_open_bytes_ruzstd, sub_wsp_verify,
    sub_wsp_version, SubWspEntryInfo, SubWspStreamInfo, SUB_WSP_ERR_BUFFER_TOO_SMALL,
    SUB_WSP_ERR_INVALID_ARG, SUB_WSP_ERR_NULL_POINTER, SUB_WSP_OK,
};
use sub_windsplat_core::{encode, Drawing, Options, Timing};

fn last_error_str() -> String {
    let ptr = sub_wsp_last_error();
    assert!(!ptr.is_null());
    // SAFETY: `sub_wsp_last_error` always returns a valid NUL-terminated string.
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

fn make_sample_stream() -> (Vec<u8>, Vec<Vec<u8>>) {
    let opts = Options {
        stride: 32,
        fps_num: 24,
        fps_den: 1,
        width: 128,
        height: 128,
        group: 4,
        level: 3,
        ..Options::default()
    };

    let mut frames = Vec::new();
    for f in 0u32..3 {
        let mut records = vec![0u8; 32 * 64];
        for (i, byte) in records.iter_mut().enumerate() {
            *byte = ((i as u32).wrapping_mul(31).wrapping_add(f * 17) & 0xff) as u8;
        }
        frames.push(records);
    }

    let mut out = Cursor::new(Vec::new());
    encode(&mut out, &opts, frames.len() as u32, |k| {
        Ok(Drawing {
            timing: Timing {
                frame: k * 2,
                hold: 2,
                lens: [1.0, 2.0, 3.0, 4.0],
            },
            records: frames[k as usize].clone(),
            cut: k == 0,
        })
    })
    .expect("encode sample stream");

    (out.into_inner(), frames)
}

#[test]
fn ffi_version_and_null_safety() {
    let ver = unsafe { CStr::from_ptr(sub_wsp_version()) }
        .to_str()
        .expect("utf-8 version");
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));

    unsafe {
        // Closing NULL is a safe no-op.
        sub_wsp_close(ptr::null_mut());

        // Null / empty open fails cleanly with thread-local error.
        assert!(sub_wsp_open_bytes(ptr::null(), 10).is_null());
        let err = last_error_str();
        assert!(!err.is_empty());

        // sub_wsp_version and sub_wsp_close preserve last_error.
        let _ = sub_wsp_version();
        sub_wsp_close(ptr::null_mut());
        assert_eq!(last_error_str(), err);

        let dummy = [0u8; 8];
        assert!(sub_wsp_open_bytes(dummy.as_ptr(), 0).is_null());
        assert!(!last_error_str().is_empty());

        // Corrupt stream fails cleanly.
        assert!(sub_wsp_open_bytes(dummy.as_ptr(), dummy.len()).is_null());
        assert!(!last_error_str().is_empty());

        // Null decoder pointers return SUB_WSP_ERR_NULL_POINTER.
        let mut info = SubWspStreamInfo::default();
        let mut entry = SubWspEntryInfo::default();
        let mut idx = 0u32;
        let mut len = 0usize;
        assert_eq!(sub_wsp_info(ptr::null(), &mut info), SUB_WSP_ERR_NULL_POINTER);
        assert_eq!(
            sub_wsp_entry_info(ptr::null(), 0, &mut entry),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_wsp_find_tick(ptr::null(), 0, &mut idx),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(
            sub_wsp_decode(ptr::null_mut(), 0, ptr::null_mut(), 0, &mut len),
            SUB_WSP_ERR_NULL_POINTER
        );
        assert_eq!(sub_wsp_verify(ptr::null_mut()), SUB_WSP_ERR_NULL_POINTER);
    }
}

#[test]
fn ffi_roundtrip_zstd_and_ruzstd() {
    let (stream, frames) = make_sample_stream();

    unsafe {
        let dec_zstd = sub_wsp_open_bytes(stream.as_ptr(), stream.len());
        assert!(!dec_zstd.is_null(), "open failed: {}", last_error_str());
        assert_eq!(last_error_str(), "");

        let mut info = SubWspStreamInfo::default();
        assert_eq!(sub_wsp_info(dec_zstd, &mut info), SUB_WSP_OK);
        assert_eq!(info.format_version, 2);
        assert_eq!(info.drawing_count, 3);
        assert_eq!(info.stride, 32);
        assert_eq!(info.width, 128);
        assert_eq!(info.height, 128);
        assert_eq!(info.fps_num, 24);
        assert_eq!(info.fps_den, 1);
        assert_eq!(info.max_frame_bytes, 32 * 64);
        assert_eq!(info.total_raw_bytes, 3 * 32 * 64);

        // Out-of-bounds index check.
        let mut entry = SubWspEntryInfo::default();
        assert_eq!(
            sub_wsp_entry_info(dec_zstd, 99, &mut entry),
            SUB_WSP_ERR_INVALID_ARG
        );
        assert!(!last_error_str().is_empty());

        // Timeline tick lookup.
        let mut tick_idx = 999u32;
        assert_eq!(sub_wsp_find_tick(dec_zstd, 3, &mut tick_idx), SUB_WSP_OK);
        assert_eq!(tick_idx, 1);
        assert_eq!(
            sub_wsp_find_tick(dec_zstd, 99, &mut tick_idx),
            SUB_WSP_ERR_INVALID_ARG
        );

        // Size query via NULL out_buf / 0 cap returns SUB_WSP_ERR_BUFFER_TOO_SMALL + exact length.
        let mut needed = 0usize;
        assert_eq!(
            sub_wsp_decode(dec_zstd, 0, ptr::null_mut(), 0, &mut needed),
            SUB_WSP_ERR_BUFFER_TOO_SMALL
        );
        assert_eq!(needed, frames[0].len());

        // Null buffer with non-zero cap is rejected.
        assert_eq!(
            sub_wsp_decode(dec_zstd, 0, ptr::null_mut(), 16, &mut needed),
            SUB_WSP_ERR_NULL_POINTER
        );

        // Overlapping out_buf and out_len is rejected with SUB_WSP_ERR_INVALID_ARG.
        let mut overlap = vec![0usize; frames[0].len().div_ceil(std::mem::size_of::<usize>())];
        let overlap_bytes = overlap.len() * std::mem::size_of::<usize>();
        assert_eq!(
            sub_wsp_decode(
                dec_zstd,
                0,
                overlap.as_mut_ptr().cast::<u8>(),
                overlap_bytes,
                overlap.as_mut_ptr(),
            ),
            SUB_WSP_ERR_INVALID_ARG
        );
        assert!(last_error_str().contains("overlap"));

        assert_eq!(sub_wsp_verify(dec_zstd), SUB_WSP_OK);

        // Decode all frames and verify byte-exact equality.
        for (i, expected) in frames.iter().enumerate() {
            assert_eq!(
                sub_wsp_entry_info(dec_zstd, i as u32, &mut entry),
                SUB_WSP_OK
            );
            assert_eq!(entry.decoded_bytes as usize, expected.len());
            assert_eq!(entry.frame, (i as u32) * 2);
            assert_eq!(entry.hold, 2);

            let mut buf = vec![0u8; expected.len()];
            let mut out_len = 0usize;
            assert_eq!(
                sub_wsp_decode(dec_zstd, i as u32, buf.as_mut_ptr(), buf.len(), &mut out_len),
                SUB_WSP_OK
            );
            assert_eq!(out_len, expected.len());
            assert_eq!(&buf, expected);
        }
        sub_wsp_close(dec_zstd);

        // Verify pure-Rust ruzstd backend parity.
        #[cfg(feature = "ruzstd")]
        {
            let dec_ru = sub_wsp_open_bytes_ruzstd(stream.as_ptr(), stream.len());
            assert!(!dec_ru.is_null(), "ruzstd open failed: {}", last_error_str());
            assert_eq!(sub_wsp_verify(dec_ru), SUB_WSP_OK);
            for (i, expected) in frames.iter().enumerate() {
                let mut buf = vec![0u8; expected.len()];
                let mut out_len = 0usize;
                assert_eq!(
                    sub_wsp_decode(dec_ru, i as u32, buf.as_mut_ptr(), buf.len(), &mut out_len),
                    SUB_WSP_OK
                );
                assert_eq!(out_len, expected.len());
                assert_eq!(&buf, expected);
            }
            sub_wsp_close(dec_ru);
        }
    }
}
