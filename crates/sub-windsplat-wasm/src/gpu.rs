//! WebGPU batch preparation and checked completion. GPU execution is
//! asynchronous JS. Only owned buffers cross the await boundary.
use crate::{
    reel::{ReelDecoder, ReelEncoder},
    to_js_error,
};
use sub_windsplat_core::reel::device::{Batch, Writer};
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct ReelGpuBatch(Batch);

#[wasm_bindgen]
impl ReelEncoder {
    /// Number of drawings awaiting encoding.
    #[wasm_bindgen(js_name = len)]
    pub fn drawing_count(&self) -> usize {
        self.drawings.len()
    }

    /// Build a single directory for this many drawings, including across
    /// multiple bounded uploads.
    pub fn gpu_writer(&self) -> Result<ReelGpuWriter, JsValue> {
        Writer::new(&self.options, self.drawings.len())
            .map(ReelGpuWriter)
            .map_err(to_js_error)
    }

    /// Prepare a batch for the ordered WebGPU profile.
    pub fn gpu_batch(&self, first: usize) -> Result<ReelGpuBatch, JsValue> {
        Batch::encode(&self.options, &self.drawings, first)
            .map(ReelGpuBatch)
            .map_err(to_js_error)
    }
}

#[wasm_bindgen]
pub struct ReelGpuWriter(Writer);

#[wasm_bindgen]
impl ReelGpuWriter {
    pub fn append(&mut self, batch: &ReelGpuBatch, planes: &[u8]) -> Result<(), JsValue> {
        self.0.append(&batch.0, planes).map_err(to_js_error)
    }

    pub fn finish(self) -> Result<Vec<u8>, JsValue> {
        self.0.finish().map_err(to_js_error)
    }
}

#[wasm_bindgen]
impl ReelDecoder {
    pub fn has_ordered(&self, first: usize, end: usize) -> Result<bool, JsValue> {
        self.inner.has_ordered(first..end).map_err(to_js_error)
    }

    /// Byte length of the requested records, excluding any external keys.
    pub fn raw_bytes(&self, first: usize, end: usize) -> Result<usize, JsValue> {
        self.inner
            .index()
            .get(first..end)
            .and_then(|rows| {
                rows.iter()
                    .try_fold(0usize, |len, e| len.checked_add(e.raw as usize))
            })
            .ok_or_else(|| JsValue::from_str("Invalid or oversized SplatReel range"))
    }

    /// Prepare an inverse batch, including any necessary out-of-range keys.
    pub fn gpu_batch(&mut self, first: usize, end: usize) -> Result<ReelGpuBatch, JsValue> {
        Batch::decode(&mut self.inner, first..end)
            .map(ReelGpuBatch)
            .map_err(to_js_error)
    }
}

#[wasm_bindgen]
impl ReelGpuBatch {
    pub fn end(&self) -> usize {
        self.0.end()
    }
    pub fn jobs(&self) -> Vec<u32> {
        self.0.jobs().as_flattened().to_vec()
    }
    pub fn input(&self) -> Vec<u8> {
        self.0.input().to_vec()
    }
    /// Read-only span for a synchronous WebGPU upload. Consume immediately,
    /// before another Wasm call, memory growth or freeing this batch.
    pub fn input_ptr(&self) -> usize {
        self.0.input().as_ptr() as usize
    }
    pub fn input_len(&self) -> usize {
        self.0.input().len()
    }
    pub fn pack(&self, result: &[u8]) -> Result<Vec<u8>, JsValue> {
        self.0.pack(result).map_err(to_js_error)
    }
    pub fn verify(&self, result: &[u8]) -> Result<usize, JsValue> {
        self.0.verify(result).map_err(to_js_error)
    }
}

#[wasm_bindgen]
pub fn reel_crc_tables() -> Vec<u32> {
    sub_windsplat_core::reel::device::crc_tables()
}

#[wasm_bindgen]
impl ReelGpuBatch {
    pub fn verify_tiles(&self, sums: &[u32]) -> Result<usize, JsValue> {
        self.0.verify_tiles(sums, 512).map_err(to_js_error)
    }
}
