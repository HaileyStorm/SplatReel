//! Portable `wgpu` WGSL GPU compute unpacker for AtlasLC (`WSA1`) 2D attribute atlases.
//!
//! Takes decoded quantized 2D attribute planes ([`DecodedAtlasPlanes`]) and unpacks them
//! directly on the GPU via `atlas_unpack.wgsl` into a 16-byte-per-splat `array<vec4<u32>>`
//! storage buffer (`STORAGE | COPY_SRC | VERTEX`), bit-identical to
//! [`DecodedAtlasPlanes::pack_gpu_splats`].

use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_windsplat_core::atlas::{
    AtlasHeader, DecodedAtlasPlanes, GpuPackedSplat, GPU_PLANE_OPACITY, GPU_PLANE_POS_X_HI,
    GPU_PLANE_POS_X_LO, GPU_PLANE_POS_Y_HI, GPU_PLANE_POS_Y_LO, GPU_PLANE_POS_Z_HI,
    GPU_PLANE_POS_Z_LO, GPU_PLANE_ROT_0, GPU_PLANE_ROT_1, GPU_PLANE_ROT_2, GPU_PLANE_ROT_3,
    GPU_PLANE_SCALE_X, GPU_PLANE_SCALE_Y, GPU_PLANE_SCALE_Z, GPU_PLANE_SH_DC_B, GPU_PLANE_SH_DC_G,
    GPU_PLANE_SH_DC_R,
};
use sub_windsplat_core::MAX_RECORDS;

use crate::{
    checked_buf_bytes, clamp_capacity, create_storage_buf, next_clamped_capacity, WgpuError,
};

/// WGSL compute shader source for unpacking `WSA1` quantized attribute planes into `array<vec4<u32>>`.
pub const ATLAS_UNPACK_WGSL: &str = include_str!("shaders/atlas_unpack.wgsl");

const ATLAS_WG_SIZE: u32 = 256;
const MAX_WG_PER_DIM: u32 = 65_535;
const INITIAL_ATLAS_CAP: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
struct AtlasUnpackParams {
    splat_count: u32,
    plane_stride_words: u32,
    flags: u32,
    pos_bits: u32,
    dispatch_row_stride: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = {
    assert!(size_of::<AtlasUnpackParams>() == 32);
    assert!(size_of::<GpuPackedSplat>() == 16);
};

/// Compute a 2D compute dispatch grid covering `word_count` packed `u32` words
/// (each invocation unpacks up to 4 splats) within WebGPU's `65535` per-dimension limit.
#[inline]
fn compute_dispatch_grid(word_count: u32) -> (u32, u32, u32) {
    let total_wg = word_count.div_ceil(ATLAS_WG_SIZE).max(1);
    let wg_x = total_wg.min(MAX_WG_PER_DIM);
    let wg_y = total_wg.div_ceil(wg_x);
    let row_stride = wg_x.saturating_mul(ATLAS_WG_SIZE);
    (wg_x, wg_y, row_stride)
}

#[inline]
fn expected_gpu_plane_words(header: &AtlasHeader) -> Result<(usize, u32), WgpuError> {
    if header.splat_count > MAX_RECORDS {
        return Err(WgpuError::InvalidInput(
            "atlas splat_count exceeds MAX_RECORDS",
        ));
    }
    if !(12..=16).contains(&header.pos_bits) {
        return Err(WgpuError::InvalidInput(
            "atlas pos_bits must be in 12..=16",
        ));
    }
    let plane_count: usize = if header.compact_rot() { 16 } else { 17 };
    let stride = header.splat_count.div_ceil(4);
    let total_words = plane_count
        .checked_mul(stride as usize)
        .ok_or(WgpuError::InvalidInput("atlas plane word count overflow"))?;
    Ok((total_words, stride))
}

fn validate_decoded_planes(planes: &DecodedAtlasPlanes) -> Result<(), WgpuError> {
    let _ = expected_gpu_plane_words(&planes.header)?;
    let n = planes.header.splat_count as usize;
    let required: [&[u8]; 16] = [
        &planes.pos_x_hi,
        &planes.pos_x_lo,
        &planes.pos_y_hi,
        &planes.pos_y_lo,
        &planes.pos_z_hi,
        &planes.pos_z_lo,
        &planes.scale_x,
        &planes.scale_y,
        &planes.scale_z,
        &planes.rot_0,
        &planes.rot_1,
        &planes.rot_2,
        &planes.opacity,
        &planes.sh_dc_r,
        &planes.sh_dc_g,
        &planes.sh_dc_b,
    ];
    if required.iter().any(|p| p.len() < n) {
        return Err(WgpuError::InvalidInput(
            "decoded atlas plane shorter than header.splat_count",
        ));
    }
    if !planes.header.compact_rot() {
        let Some(ref rot3) = planes.rot_3 else {
            return Err(WgpuError::InvalidInput(
                "missing rot_3 plane for full-precision rotation atlas",
            ));
        };
        if rot3.len() < n {
            return Err(WgpuError::InvalidInput(
                "decoded rot_3 plane shorter than header.splat_count",
            ));
        }
    }
    Ok(())
}

/// Pack decoded byte planes directly into a reusable `Vec<u32>` scratch buffer without
/// per-call heap reallocation when capacity suffices.
fn pack_planes_into_words(planes: &DecodedAtlasPlanes, out: &mut Vec<u32>) {
    let n = planes.header.splat_count as usize;
    let stride = planes.gpu_plane_stride_words() as usize;
    let total_words = planes.gpu_plane_count() * stride;
    out.resize(total_words, 0);

    let mut pack_one = |plane_idx: usize, src: &[u8]| {
        let dst = &mut out[plane_idx * stride..(plane_idx + 1) * stride];
        let src = &src[..n];
        let chunks = src.chunks_exact(4);
        let rem = chunks.remainder();
        for (slot, c) in dst.iter_mut().zip(chunks) {
            *slot = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 4];
            tail[..rem.len()].copy_from_slice(rem);
            dst[n / 4] = u32::from_le_bytes(tail);
        }
    };

    pack_one(GPU_PLANE_POS_X_HI, &planes.pos_x_hi);
    pack_one(GPU_PLANE_POS_X_LO, &planes.pos_x_lo);
    pack_one(GPU_PLANE_POS_Y_HI, &planes.pos_y_hi);
    pack_one(GPU_PLANE_POS_Y_LO, &planes.pos_y_lo);
    pack_one(GPU_PLANE_POS_Z_HI, &planes.pos_z_hi);
    pack_one(GPU_PLANE_POS_Z_LO, &planes.pos_z_lo);
    pack_one(GPU_PLANE_SCALE_X, &planes.scale_x);
    pack_one(GPU_PLANE_SCALE_Y, &planes.scale_y);
    pack_one(GPU_PLANE_SCALE_Z, &planes.scale_z);
    pack_one(GPU_PLANE_ROT_0, &planes.rot_0);
    pack_one(GPU_PLANE_ROT_1, &planes.rot_1);
    pack_one(GPU_PLANE_ROT_2, &planes.rot_2);
    pack_one(GPU_PLANE_OPACITY, &planes.opacity);
    pack_one(GPU_PLANE_SH_DC_R, &planes.sh_dc_r);
    pack_one(GPU_PLANE_SH_DC_G, &planes.sh_dc_g);
    pack_one(GPU_PLANE_SH_DC_B, &planes.sh_dc_b);
    if let Some(ref rot3) = planes.rot_3 {
        pack_one(GPU_PLANE_ROT_3, rot3);
    }
}

/// Reusable `wgpu` GPU compute unpacker for AtlasLC (`WSA1`) 2D attribute atlases.
///
/// Pre-compiles `atlas_unpack.wgsl` once in [`Self::new`] and reuses GPU storage buffers,
/// bind groups, and host packing scratch across calls with zero reallocations or bind-group
/// rebuilds while `splat_count <= capacity`.
pub struct AtlasReconstructor {
    device: wgpu::Device,
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    params_buf: wgpu::Buffer,
    planes_buf: wgpu::Buffer,
    planes_cap_words: usize,
    output_buf: wgpu::Buffer,
    output_cap_splats: usize,
    bg: wgpu::BindGroup,
    buffer_generation: u64,
    plane_scratch: Vec<u32>,
    #[cfg(not(target_arch = "wasm32"))]
    readback_buf: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    readback_cap_splats: usize,
    last_count: u32,
}

impl AtlasReconstructor {
    /// Pre-compile `atlas_unpack.wgsl` and allocate initial reusable GPU buffers.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_capacity(device, INITIAL_ATLAS_CAP)
    }

    /// Pre-compile `atlas_unpack.wgsl` with buffers pre-sized for `initial_splats` Gaussians.
    pub fn with_capacity(device: &wgpu::Device, initial_splats: usize) -> Self {
        let output_cap_splats = clamp_capacity(initial_splats, INITIAL_ATLAS_CAP);
        let planes_cap_words = 17usize
            .saturating_mul(output_cap_splats.div_ceil(4))
            .max(16);

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-atlas-unpack-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<AtlasUnpackParams>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-atlas-unpack-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-atlas-unpack-shader"),
            source: wgpu::ShaderSource::Wgsl(ATLAS_UNPACK_WGSL.into()),
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("subwsp-atlas-unpack-pipeline"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("atlas_unpack"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-unpack-params"),
            size: size_of::<AtlasUnpackParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let planes_buf = create_storage_buf(
            device,
            "subwsp-atlas-planes",
            checked_buf_bytes(planes_cap_words, size_of::<u32>()),
            wgpu::BufferUsages::COPY_DST,
        );

        let output_buf = create_storage_buf(
            device,
            "subwsp-atlas-output",
            checked_buf_bytes(output_cap_splats, size_of::<GpuPackedSplat>()),
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::VERTEX,
        );

        let bg = Self::build_bind_group(device, &bgl, &params_buf, &planes_buf, &output_buf);

        Self {
            device: device.clone(),
            bgl,
            pipeline,
            params_buf,
            planes_buf,
            planes_cap_words,
            output_buf,
            output_cap_splats,
            bg,
            buffer_generation: 0,
            plane_scratch: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            readback_buf: None,
            #[cfg(not(target_arch = "wasm32"))]
            readback_cap_splats: 0,
            last_count: 0,
        }
    }

    fn build_bind_group(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        params_buf: &wgpu::Buffer,
        planes_buf: &wgpu::Buffer,
        output_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-atlas-unpack-bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: planes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buf.as_entire_binding(),
                },
            ],
        })
    }

    #[inline]
    fn validate_device(&self, device: &wgpu::Device) -> Result<(), WgpuError> {
        if device != &self.device {
            return Err(WgpuError::InvalidInput(
                "wgpu::Device does not match the device that created this AtlasReconstructor",
            ));
        }
        Ok(())
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, splat_count: usize, plane_words: usize) {
        let mut rebuilt = false;
        if splat_count > self.output_cap_splats {
            let new_cap = next_clamped_capacity(splat_count);
            self.output_buf = create_storage_buf(
                device,
                "subwsp-atlas-output",
                checked_buf_bytes(new_cap, size_of::<GpuPackedSplat>()),
                wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::VERTEX,
            );
            self.output_cap_splats = new_cap;
            rebuilt = true;
        }
        // Size `planes_buf` alongside `output_cap_splats` so switching between 16-plane
        // compact-rot and 17-plane full-rot at `<= output_cap_splats` never forces a second
        // reallocation or bind-group rebuild.
        let required_plane_words = plane_words.max(17usize.saturating_mul(self.output_cap_splats.div_ceil(4)));
        if plane_words > self.planes_cap_words {
            let new_cap = required_plane_words
                .checked_next_power_of_two()
                .unwrap_or(required_plane_words);
            self.planes_buf = create_storage_buf(
                device,
                "subwsp-atlas-planes",
                checked_buf_bytes(new_cap, size_of::<u32>()),
                wgpu::BufferUsages::COPY_DST,
            );
            self.planes_cap_words = new_cap;
            rebuilt = true;
        }
        if rebuilt {
            self.bg = Self::build_bind_group(
                device,
                &self.bgl,
                &self.params_buf,
                &self.planes_buf,
                &self.output_buf,
            );
            self.buffer_generation += 1;
        }
    }

    fn submit_raw_planes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &AtlasHeader,
        plane_words: &[u32],
        #[cfg(not(target_arch = "wasm32"))] copy_to_readback: bool,
    ) -> Result<Option<wgpu::SubmissionIndex>, WgpuError> {
        self.validate_device(device)?;
        let (expected_words, stride) = expected_gpu_plane_words(header)?;
        if plane_words.len() < expected_words {
            return Err(WgpuError::InvalidInput(
                "plane_words slice shorter than required GPU atlas plane buffer",
            ));
        }

        let count = header.splat_count;
        self.last_count = count;
        if count == 0 {
            return Ok(None);
        }

        self.ensure_capacity(device, count as usize, expected_words);

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback
            && (self.readback_buf.is_none() || count as usize > self.readback_cap_splats)
        {
            let new_cap = next_clamped_capacity(count as usize);
            self.readback_buf = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subwsp-atlas-readback"),
                size: checked_buf_bytes(new_cap, size_of::<GpuPackedSplat>()),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.readback_cap_splats = new_cap;
        }

        let (wg_x, wg_y, row_stride) = compute_dispatch_grid(stride);
        let params = AtlasUnpackParams {
            splat_count: count,
            plane_stride_words: stride,
            flags: u32::from(header.flags),
            pos_bits: u32::from(header.pos_bits),
            dispatch_row_stride: row_stride,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(
            &self.planes_buf,
            0,
            bytemuck::cast_slice(&plane_words[..expected_words]),
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-unpack-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-atlas-unpack-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback {
            let byte_len = checked_buf_bytes(count as usize, size_of::<GpuPackedSplat>());
            let rb = self.readback_buf.as_ref().ok_or(WgpuError::ReadbackFailed(
                "atlas readback staging buffer missing",
            ))?;
            encoder.copy_buffer_to_buffer(&self.output_buf, 0, rb, 0, byte_len);
        }

        let sub = queue.submit(std::iter::once(encoder.finish()));
        Ok(Some(sub))
    }

    fn submit_decoded_planes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &DecodedAtlasPlanes,
        #[cfg(not(target_arch = "wasm32"))] copy_to_readback: bool,
    ) -> Result<Option<wgpu::SubmissionIndex>, WgpuError> {
        validate_decoded_planes(planes)?;
        let mut scratch = std::mem::take(&mut self.plane_scratch);
        pack_planes_into_words(planes, &mut scratch);
        let res = self.submit_raw_planes(
            device,
            queue,
            &planes.header,
            &scratch,
            #[cfg(not(target_arch = "wasm32"))]
            copy_to_readback,
        );
        self.plane_scratch = scratch;
        res
    }

    /// Unpack decoded `WSA1` quantized attribute planes on the GPU into the zero-copy
    /// GPU-resident storage buffer (`array<vec4<u32>>`, 16 bytes per splat).
    pub fn unpack(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &DecodedAtlasPlanes,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let _ = self.submit_decoded_planes(
            device,
            queue,
            planes,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        )?;
        Ok(&self.output_buf)
    }

    /// Unpack pre-packed contiguous GPU plane words (produced by
    /// [`DecodedAtlasPlanes::to_gpu_plane_words`]) into the GPU-resident output buffer.
    pub fn unpack_raw_planes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        header: &AtlasHeader,
        plane_words: &[u32],
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let _ = self.submit_raw_planes(
            device,
            queue,
            header,
            plane_words,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        )?;
        Ok(&self.output_buf)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn readback_mapped<T>(
        &mut self,
        count: usize,
        sub: Option<wgpu::SubmissionIndex>,
        map_words: impl FnOnce(&[u32]) -> T,
    ) -> Result<T, WgpuError> {
        let byte_len = checked_buf_bytes(count, size_of::<GpuPackedSplat>());
        let readback = self.readback_buf.take().ok_or(WgpuError::ReadbackFailed(
            "atlas readback staging buffer missing",
        ))?;

        let slice = readback.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });

        if let Some(sub) = &sub {
            self.device
                .poll(wgpu::Maintain::WaitForSubmissionIndex(sub.clone()));
        } else {
            self.device.poll(wgpu::Maintain::Wait);
        }
        let map_res = match rx.try_recv() {
            Ok(res) => Ok(res),
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                self.device.poll(wgpu::Maintain::Wait);
                rx.recv()
                    .map_err(|_| WgpuError::ReadbackFailed("buffer map callback dropped"))
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err(WgpuError::ReadbackFailed("buffer map callback dropped"))
            }
        };

        match map_res {
            Ok(Ok(())) => {
                struct UnmapGuard<'a> {
                    buf: &'a wgpu::Buffer,
                }
                impl Drop for UnmapGuard<'_> {
                    fn drop(&mut self) {
                        self.buf.unmap();
                    }
                }

                let out = {
                    let _unmap_guard = UnmapGuard { buf: &readback };
                    let data = slice.get_mapped_range();
                    let u32_words: &[u32] = bytemuck::cast_slice(&data);
                    let out = map_words(&u32_words[..count * 4]);
                    drop(data);
                    out
                };
                self.readback_buf = Some(readback);
                Ok(out)
            }
            Ok(Err(_)) => {
                drop(readback);
                self.readback_cap_splats = 0;
                Err(WgpuError::ReadbackFailed("buffer map_async failed"))
            }
            Err(e) => {
                drop(readback);
                self.readback_cap_splats = 0;
                Err(e)
            }
        }
    }

    /// Unpack decoded `WSA1` planes on the GPU and synchronously read back the
    /// `splat_count * 4` packed `u32` words (`array<vec4<u32>>`) into host memory.
    ///
    /// Native-only (`#[cfg(not(target_arch = "wasm32"))]`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn unpack_to_u32_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &DecodedAtlasPlanes,
    ) -> Result<Vec<u32>, WgpuError> {
        let sub = self.submit_decoded_planes(device, queue, planes, true)?;
        let count = planes.header.splat_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        self.readback_mapped(count, sub, |words| words.to_vec())
    }

    /// Unpack decoded `WSA1` planes on the GPU and synchronously read back
    /// `splat_count` [`GpuPackedSplat`] records directly from mapped staging memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn unpack_to_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        planes: &DecodedAtlasPlanes,
    ) -> Result<Vec<GpuPackedSplat>, WgpuError> {
        let sub = self.submit_decoded_planes(device, queue, planes, true)?;
        let count = planes.header.splat_count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        self.readback_mapped(count, sub, |words| {
            let mut out = Vec::with_capacity(count);
            for c in words.chunks_exact(4) {
                out.push(GpuPackedSplat {
                    words: [c[0], c[1], c[2], c[3]],
                });
            }
            out
        })
    }

    /// GPU-resident packed output buffer (`array<vec4<u32>>`, 16 bytes per splat).
    #[inline]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output_buf
    }

    /// Number of valid packed splat records written by the most recent unpack call.
    #[inline]
    pub fn last_count(&self) -> u32 {
        self.last_count
    }

    /// Current allocated output splat capacity before GPU buffer growth is required.
    #[inline]
    pub fn capacity_splats(&self) -> usize {
        self.output_cap_splats
    }

    /// Monotonic counter incremented only when GPU storage buffers grow and the bind group
    /// is rebuilt (`0` after construction; stays constant across repeated calls at `<= capacity`).
    #[inline]
    pub fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sub_windsplat_core::atlas::FLAG_COMPACT_ROT_8BIT;

    fn dummy_header(splat_count: u32, pos_bits: u8, compact_rot: bool) -> AtlasHeader {
        AtlasHeader {
            version: 1,
            flags: if compact_rot { FLAG_COMPACT_ROT_8BIT } else { 0 },
            pos_bits,
            splat_count,
            atlas_width: 16,
            atlas_height: 16,
            pos_min_m: [-1.0; 3],
            pos_max_m: [1.0; 3],
            scale_log_min: -6.0,
            scale_log_max: 0.0,
            sh_min: -1.0,
            sh_max: 1.0,
            opacity_min: -4.0,
            opacity_max: 4.0,
            header_crc32: 0,
        }
    }

    #[test]
    fn dispatch_grid_covers_small_and_large_counts_within_webgpu_limits() {
        for count in [
            1u32,
            2,
            3,
            4,
            5,
            255,
            256,
            257,
            100_000,
            16_776_960,
            67_107_840,
            67_107_841,
            80_000_000,
        ] {
            let word_count = count.div_ceil(4);
            let (wg_x, wg_y, row_stride) = compute_dispatch_grid(word_count);
            assert!((1..=MAX_WG_PER_DIM).contains(&wg_x));
            assert!((1..=MAX_WG_PER_DIM).contains(&wg_y));
            assert_eq!(row_stride, wg_x * ATLAS_WG_SIZE);
            assert!(
                u64::from(wg_x) * u64::from(wg_y) * u64::from(ATLAS_WG_SIZE)
                    >= u64::from(word_count)
            );
            assert!(
                u64::from(wg_x) * u64::from(wg_y) * u64::from(ATLAS_WG_SIZE) * 4
                    >= u64::from(count)
            );
        }
    }

    #[test]
    fn expected_plane_words_validates_pos_bits_and_max_records() {
        let (words_full, stride) = expected_gpu_plane_words(&dummy_header(13, 16, false)).unwrap();
        assert_eq!(stride, 4);
        assert_eq!(words_full, 17 * 4);

        let (words_compact, stride_c) =
            expected_gpu_plane_words(&dummy_header(13, 12, true)).unwrap();
        assert_eq!(stride_c, 4);
        assert_eq!(words_compact, 16 * 4);

        assert!(expected_gpu_plane_words(&dummy_header(10, 11, false)).is_err());
        assert!(expected_gpu_plane_words(&dummy_header(10, 17, false)).is_err());
        assert!(expected_gpu_plane_words(&dummy_header(MAX_RECORDS + 1, 16, false)).is_err());
    }
}
