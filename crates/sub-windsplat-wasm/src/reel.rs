//! JS bindings use an owned stream and cache the directory, field, previous
//! anchor and codec buffers for the lifetime of each worker.
use super::to_js_error;
use sub_windsplat_core::{reel, wire::validate_options, Drawing, Error, Options, Timing};
use wasm_bindgen::prelude::*;

/// Fit RGBA8 with optional x, y, sigma triples, a registered reference
/// and a grayscale detail mask. Pass empty arrays for absent guides.
#[wasm_bindgen]
pub fn fit_human(
    width: u32,
    height: u32,
    rgba: &[u8],
    landmarks: &[f32],
    reference: &[u8],
    focus: &[u8],
) -> Result<Vec<u8>, JsValue> {
    let guides = reel::FitGuides {
        landmarks,
        reference,
        focus,
    };
    reel::fit_rgba(width, height, rgba, guides).map_err(to_js_error)
}

/// Back-project fitted cells at optical-axis depth in millimetres.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn fit_scene(
    width: u32,
    height: u32,
    rgba: &[u8],
    depth: &[u16],
    lens: &[f32],
    landmarks: &[f32],
    reference: &[u8],
    focus: &[u8],
) -> Result<Vec<u8>, JsValue> {
    let lens = lens
        .try_into()
        .map_err(|_| to_js_error(Error::Invalid("SplatReel lens length")))?;
    let guides = reel::FitGuides {
        landmarks,
        reference,
        focus,
    };
    reel::fit_scene(width, height, rgba, depth, lens, guides).map_err(to_js_error)
}

/// Project current-frame colors onto the sparse, tracked facial surface.
#[wasm_bindgen]
pub fn fit_portrait(
    width: u32,
    height: u32,
    rgba: &[u8],
    head: &[u8],
    lens: &[f32],
) -> Result<Vec<u8>, JsValue> {
    let lens = lens
        .try_into()
        .map_err(|_| to_js_error(Error::Invalid("SplatReel lens length")))?;
    reel::fit_portrait(width, height, rgba, head, lens).map_err(to_js_error)
}

#[wasm_bindgen]
pub struct ReelDecoder {
    pub(crate) inner: reel::Decoder<'static>,
}

#[wasm_bindgen]
impl ReelDecoder {
    /// Open and validate the directory of a SplatReel clip.
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<ReelDecoder, JsValue> {
        Ok(Self {
            inner: reel::Decoder::from_vec(bytes).map_err(to_js_error)?,
        })
    }

    /// [stride, width, height, fps numerator, fps denominator, group].
    pub fn options(&self) -> Vec<u32> {
        let o = self.inner.options();
        vec![o.stride, o.width, o.height, o.fps_num, o.fps_den, o.group]
    }

    /// Ten u32 words per row. Frame, hold, count, key, coding, CRC, then the
    /// four IEEE-754 lens words. Transfer the table once when opening a clip.
    pub fn index(&self) -> Vec<u32> {
        let index = self.inner.index();
        let mut rows = Vec::with_capacity(index.len() * 10);
        for e in index {
            rows.extend_from_slice(&[
                e.timing.frame,
                e.timing.hold,
                e.count,
                e.key,
                e.coding,
                e.crc,
            ]);
            rows.extend(e.timing.lens.map(f32::to_bits));
        }
        rows
    }

    pub fn find(&self, tick: u32) -> Result<usize, JsValue> {
        self.inner.find(tick).map_err(to_js_error)
    }

    /// Read-only view into the seek cache. Obtain the size with raw_bytes
    /// first, then consume synchronously before another Wasm call, memory
    /// growth or destruction. Prefer decode for an owned JavaScript copy.
    pub fn decode_ptr(&mut self, index: usize) -> Result<usize, JsValue> {
        Ok(self.inner.decode(index).map_err(to_js_error)?.as_ptr() as usize)
    }

    /// Return an independent buffer, safe to transfer out of the worker.
    pub fn decode(&mut self, index: usize) -> Result<Vec<u8>, JsValue> {
        Ok(self.inner.decode(index).map_err(to_js_error)?.to_vec())
    }
}

#[wasm_bindgen]
pub struct ReelEncoder {
    pub(crate) options: Options,
    pub(crate) drawings: Vec<Drawing>,
}

#[wasm_bindgen]
impl ReelEncoder {
    #[wasm_bindgen(constructor)]
    pub fn new(
        stride: u32,
        width: u32,
        height: u32,
        fps_num: u32,
        fps_den: u32,
        group: u32,
    ) -> Result<ReelEncoder, JsValue> {
        let options = Options {
            stride,
            width,
            height,
            fps_num,
            fps_den,
            group,
            ..Options::default()
        };
        validate_options(&options).map_err(to_js_error)?;
        Ok(Self {
            options,
            drawings: Vec::new(),
        })
    }

    /// Append one fitted drawing. The native planner validates the timeline,
    /// floating-point metadata and record sizes on finish.
    pub fn add(
        &mut self,
        records: Vec<u8>,
        frame: u32,
        hold: u32,
        cut: bool,
        lens: &[f32],
    ) -> Result<(), JsValue> {
        let lens = lens
            .try_into()
            .map_err(|_| to_js_error(Error::Invalid("SplatReel lens length")))?;
        self.drawings.push(Drawing {
            timing: Timing { frame, hold, lens },
            records,
            cut,
        });
        Ok(())
    }

    pub fn finish(&self) -> Result<Vec<u8>, JsValue> {
        reel::encode(&self.options, &self.drawings).map_err(to_js_error)
    }

    pub fn finish_best(&self) -> Result<Vec<u8>, JsValue> {
        reel::encode_best(&self.options, &self.drawings).map_err(to_js_error)
    }

    pub fn finish_best_with_field(&self, field: &[u8]) -> Result<Vec<u8>, JsValue> {
        reel::encode_best_with_field(&self.options, &self.drawings, field).map_err(to_js_error)
    }

    pub fn finish_human(&self) -> Result<Vec<u8>, JsValue> {
        reel::encode_human(&self.options, &self.drawings).map_err(to_js_error)
    }

    pub fn finish_human_with_field(&self, field: &[u8]) -> Result<Vec<u8>, JsValue> {
        reel::encode_human_with_field(&self.options, &self.drawings, field).map_err(to_js_error)
    }

    /// Prepare an ordered clip for GPU playback on a machine without a GPU.
    pub fn finish_ordered(&self) -> Result<Vec<u8>, JsValue> {
        reel::encode_ordered(&self.options, &self.drawings).map_err(to_js_error)
    }

    /// The compressed prediction field shared by all workers.
    pub fn learn_field(&self) -> Result<Vec<u8>, JsValue> {
        reel::learn_field(&self.options, &self.drawings).map_err(to_js_error)
    }

    pub fn finish_with_field(&self, field: &[u8]) -> Result<Vec<u8>, JsValue> {
        reel::encode_with_field(&self.options, &self.drawings, field).map_err(to_js_error)
    }
}

/// Assemble encoded groups without decoding them a second time.
#[derive(Default)]
#[wasm_bindgen]
pub struct ReelJoiner {
    parts: Vec<Vec<u8>>,
}

#[wasm_bindgen]
impl ReelJoiner {
    #[wasm_bindgen(constructor)]
    pub fn new() -> ReelJoiner {
        Self::default()
    }

    pub fn add(&mut self, part: Vec<u8>) {
        self.parts.push(part);
    }

    pub fn finish(&self) -> Result<Vec<u8>, JsValue> {
        reel::join(&self.parts).map_err(to_js_error)
    }
}
