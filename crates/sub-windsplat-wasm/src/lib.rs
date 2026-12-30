//! Pure-Rust WebAssembly (`wasm-bindgen`) decoder for WindSplat (`WSP2`–`WSP6`) streams.
//!
//! Uses `sub-windsplat-core` with the `#![no_std]` pure-Rust `ruzstd` backend (zero C code).

#![forbid(unsafe_code)]

use sub_windsplat_core::{Decoder, Error, RuzstdDecoder};
use wasm_bindgen::prelude::*;

/// Return the `sub-windsplat-wasm` crate version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// WebAssembly streaming random-access WindSplat (`WSP2`–`WSP6`) decoder.
#[wasm_bindgen]
pub struct WspDecoder {
    inner: Decoder<Vec<u8>, RuzstdDecoder>,
}

impl WspDecoder {
    fn from_bytes_inner(bytes: Vec<u8>) -> Result<Self, Error> {
        let inner = Decoder::new(bytes, RuzstdDecoder::new())?;
        Ok(Self { inner })
    }

    fn decode_inner(&mut self, index: usize) -> Result<Vec<u8>, Error> {
        let bytes = self.inner.decode(index)?;
        Ok(bytes.to_vec())
    }

    fn verify_inner(&mut self) -> Result<(), Error> {
        let count = self.inner.index().len();
        for i in 0..count {
            let _ = self.inner.decode(i)?;
        }
        Ok(())
    }

    fn find_inner(&self, tick: u32) -> Result<usize, Error> {
        self.inner.find(tick)
    }

    fn entry_inner(&self, index: usize) -> Result<&sub_windsplat_core::Entry, Error> {
        self.inner
            .index()
            .get(index)
            .ok_or(Error::Invalid("Drawing index out of range"))
    }
}

#[inline]
fn to_js_error(err: Error) -> JsValue {
    JsValue::from_str(&err.to_string())
}

#[wasm_bindgen]
impl WspDecoder {
    /// Parse and validate a WindSplat (`WSP2`–`WSP6`) container from raw bytes.
    ///
    /// Takes ownership of the transferred `Uint8Array` buffer directly (zero extra clone).
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<WspDecoder, JsValue> {
        Self::from_bytes_inner(bytes).map_err(to_js_error)
    }

    /// Number of drawings stored in the stream.
    #[wasm_bindgen]
    pub fn drawing_count(&self) -> usize {
        self.inner.index().len()
    }

    /// Registration grid width in pixels.
    #[wasm_bindgen]
    pub fn width(&self) -> u32 {
        self.inner.options().width
    }

    /// Registration grid height in pixels.
    #[wasm_bindgen]
    pub fn height(&self) -> u32 {
        self.inner.options().height
    }

    /// Record byte stride (`16` for registered splats, `32` for ordered splats).
    #[wasm_bindgen]
    pub fn stride(&self) -> u32 {
        self.inner.options().stride
    }

    /// Container format version (`2..=6`).
    #[wasm_bindgen]
    pub fn format_version(&self) -> u32 {
        self.inner.version()
    }

    /// Timeline ticks per second numerator.
    #[wasm_bindgen]
    pub fn fps_num(&self) -> u32 {
        self.inner.options().fps_num
    }

    /// Timeline ticks per second denominator.
    #[wasm_bindgen]
    pub fn fps_den(&self) -> u32 {
        self.inner.options().fps_den
    }

    /// Locate the drawing index covering timeline `tick`.
    #[wasm_bindgen]
    pub fn find(&self, tick: u32) -> Result<usize, JsValue> {
        self.find_inner(tick).map_err(to_js_error)
    }

    /// Number of splat records in drawing `index`.
    #[wasm_bindgen]
    pub fn drawing_record_count(&self, index: usize) -> Result<u32, JsValue> {
        self.entry_inner(index).map(|e| e.count).map_err(to_js_error)
    }

    /// Starting timeline tick of drawing `index`.
    #[wasm_bindgen]
    pub fn drawing_tick(&self, index: usize) -> Result<u32, JsValue> {
        self.entry_inner(index)
            .map(|e| e.timing.frame)
            .map_err(to_js_error)
    }

    /// Hold duration in ticks of drawing `index`.
    #[wasm_bindgen]
    pub fn drawing_hold(&self, index: usize) -> Result<u32, JsValue> {
        self.entry_inner(index)
            .map(|e| e.timing.hold)
            .map_err(to_js_error)
    }

    /// Decode drawing `index` into raw little-endian splat record bytes.
    #[wasm_bindgen]
    pub fn decode(&mut self, index: usize) -> Result<Vec<u8>, JsValue> {
        self.decode_inner(index).map_err(to_js_error)
    }

    /// Decode and CRC-verify every drawing in the stream.
    #[wasm_bindgen]
    pub fn verify(&mut self) -> Result<(), JsValue> {
        self.verify_inner().map_err(to_js_error)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use sub_windsplat_core::{
        accelerate_with, encode_with, track_with, tree_with, Drawing, Options, Point, Timing,
        TrackOptions, TreeOptions, ZstdCodec,
    };

    fn make_registered_frame(w: u32, h: u32, seed: u32) -> Vec<u8> {
        let mut out = Vec::new();
        for y in (0..h.min(32)).step_by(4) {
            for x in (0..w.min(32)).step_by(4) {
                let p = Point {
                    x: (x * 16 + 8) as u16,
                    y: (y * 16 + 8) as u16,
                    z: (50_000u32.saturating_sub(y * 100 + x * 7 + seed * 13)) as u16,
                    dx: 128u8.wrapping_add(((x + seed) % 7) as u8),
                    dy: 128u8.wrapping_sub(((y + seed) % 5) as u8),
                    major: 16,
                    minor: 12,
                    angle: ((x * 5 + y * 3 + seed * 11) & 0xff) as u8,
                    thickness: 8,
                    r: ((x * 9 + seed * 17) & 0xff) as u8,
                    g: ((y * 11 + seed * 23) & 0xff) as u8,
                    b: (((x + y) * 7 + seed * 5) & 0xff) as u8,
                    a: 255,
                };
                let mut rec = [0u8; 16];
                p.write_le_bytes(&mut rec);
                out.extend_from_slice(&rec);
            }
        }
        out
    }

    #[test]
    fn wasm_decoder_roundtrips_wsp6_stream() {
        let opts = Options {
            stride: 16,
            width: 64,
            height: 64,
            group: 4,
            level: 3,
            motion: true,
            lattice: true,
            ..Options::default()
        };
        let frames: Vec<Drawing> = (0..3u32)
            .map(|i| Drawing {
                timing: Timing {
                    frame: i * 2,
                    hold: 2,
                    lens: [24.0, 0.0, 0.0, 1.0],
                },
                records: make_registered_frame(64, 64, i),
                cut: false,
            })
            .collect();

        let mut z = ZstdCodec::new().unwrap();
        let mut wsp3 = Vec::new();
        encode_with(
            &mut wsp3,
            &opts,
            frames.len() as u32,
            |i| Ok(frames[i as usize].clone()),
            &mut z,
        )
        .unwrap();
        let mut wsp4 = Vec::new();
        track_with(
            &mut wsp4,
            wsp3.as_slice(),
            ZstdCodec::new().unwrap(),
            &mut z,
            &TrackOptions {
                level: 3,
                tight: false,
                cuts: Vec::new(),
            },
            None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
        )
        .unwrap();
        let mut wsp5 = Vec::new();
        tree_with(
            &mut wsp5,
            wsp4.as_slice(),
            ZstdCodec::new().unwrap(),
            &mut z,
            &TreeOptions {
                level: 3,
                tight: false,
            },
        )
        .unwrap();
        let mut wsp6 = Vec::new();
        accelerate_with(
            &mut wsp6,
            wsp5.as_slice(),
            ZstdCodec::new().unwrap(),
            &mut z,
            &TreeOptions {
                level: 3,
                tight: false,
            },
        )
        .unwrap();

        let mut dec = WspDecoder::from_bytes_inner(wsp6).unwrap();
        assert_eq!(dec.drawing_count(), 3);
        assert_eq!(dec.width(), 64);
        assert_eq!(dec.height(), 64);
        assert_eq!(dec.stride(), 16);
        assert_eq!(dec.format_version(), 6);
        assert_eq!(dec.find_inner(3).unwrap(), 1);
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
        dec.verify_inner().unwrap();
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(dec.decode_inner(i).unwrap(), frame.records);
        }
    }
}
