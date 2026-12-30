//! Portable `wgpu` GPU-accelerated Stage 1–2 batch encoder for AtlasLC (`WSA1`).
//!
//! Offloads coarse-cell `G x G x G` voxelization, atomic cell histogramming, 6-neighbor
//! exterior silhouette classification, importance scoring, and spherical rank key generation
//! to `atlas_gpu_encode.wgsl` (`naga::Capabilities::empty()`), then completes deterministic
//! water-filling selection, 1-to-1 collision-free spherical ordering, and Stage 3 `WSA1`
//! packing via [`sub_windsplat_core::atlas::pack_indexed_atlas_with`].

use std::mem::size_of;
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_windsplat_core::atlas::{AtlasOptions, Gaussian3D};
#[cfg(not(target_arch = "wasm32"))]
use sub_windsplat_core::atlas::{
    choose_atlas_dimensions, pack_indexed_atlas_with, AtlasInfo, NoZstdCodec,
};
#[cfg(not(target_arch = "wasm32"))]
use sub_windsplat_core::FrameEncoder;
use sub_windsplat_core::MAX_RECORDS;

use crate::{checked_buf_bytes, create_storage_buf, WgpuError};

/// WGSL compute shader for GPU Stage 1-2 voxelization, boundary scoring, and spherical keys.
pub const ATLAS_GPU_ENCODE_WGSL: &str = include_str!("shaders/atlas_gpu_encode.wgsl");

const ENC_WG_SIZE: u32 = 256;
const MAX_WG_PER_DIM: u32 = 65_535;
const INITIAL_ENC_CAP: usize = 1024;
const MAX_GRID_RES: u32 = 64;
const MAX_GRID_CELLS: usize = (MAX_GRID_RES as usize) * (MAX_GRID_RES as usize) * (MAX_GRID_RES as usize);

/// 64-byte (`16`-byte aligned) GPU input Gaussian layout for `atlas_gpu_encode.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuInputGaussian {
    /// `(x_m, y_m, z_m, logit_opacity)`.
    pub pos_opacity: [f32; 4],
    /// `(log_sx, log_sy, log_sz, 0.0)`.
    pub scale_pad: [f32; 4],
    /// `(w, x, y, z)` orientation quaternion.
    pub rot_quat: [f32; 4],
    /// `(sh_dc_r, sh_dc_g, sh_dc_b, 0.0)`.
    pub sh_dc_pad: [f32; 4],
}

impl From<&Gaussian3D> for GpuInputGaussian {
    #[inline]
    fn from(g: &Gaussian3D) -> Self {
        Self {
            pos_opacity: [g.pos[0], g.pos[1], g.pos[2], g.opacity],
            scale_pad: [g.scale[0], g.scale[1], g.scale[2], 0.0],
            rot_quat: g.rot,
            sh_dc_pad: [g.sh_dc[0], g.sh_dc[1], g.sh_dc[2], 0.0],
        }
    }
}

/// Per-splat GPU-computed Stage 1–2 output (`cell_id`, boosted `importance`, quantized spherical keys).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuSplatMetrics {
    pub cell_id: u32,
    pub importance: f32,
    /// `(theta_q14 << 14) | phi_q14`.
    pub sph_theta_phi: u32,
    /// `r_q14` in `0..=16383`.
    pub sph_r: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct GpuEncodeParams {
    splat_count: u32,
    grid_res: u32,
    total_cells: u32,
    dispatch_row_stride: u32,
    bbox_min: [f32; 4],
    inv_extent: [f32; 4],
    center_inv_radius: [f32; 4],
    silhouette_weight: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

const _: () = {
    assert!(size_of::<GpuInputGaussian>() == 64);
    assert!(size_of::<GpuSplatMetrics>() == 16);
    assert!(size_of::<GpuEncodeParams>() == 80);
};

/// GPU-computed Stage 1–2 summary ready for deterministic water-filling & Stage 3 packing.
#[derive(Clone, Debug)]
pub struct GpuEncodeMetricsOutput {
    pub cell_counts: Vec<u32>,
    pub cell_boundary: Vec<u32>,
    pub metrics: Vec<GpuSplatMetrics>,
}

/// Reusable GPU Stage 1–2 batch encoder for AtlasLC (`WSA1`).
pub struct AtlasGpuEncoder {
    device: wgpu::Device,
    bgl: wgpu::BindGroupLayout,
    clear_pipeline: wgpu::ComputePipeline,
    voxelize_pipeline: wgpu::ComputePipeline,
    boundary_pipeline: wgpu::ComputePipeline,
    boost_pipeline: wgpu::ComputePipeline,

    params_buf: wgpu::Buffer,
    gaussians_buf: wgpu::Buffer,
    cell_counts_buf: wgpu::Buffer,
    cell_boundary_buf: wgpu::Buffer,
    metrics_buf: wgpu::Buffer,
    bg: wgpu::BindGroup,

    cap_splats: usize,
    buffer_generation: u64,
    input_scratch: Vec<GpuInputGaussian>,

    #[cfg(not(target_arch = "wasm32"))]
    rb_counts: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    rb_boundary: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    rb_metrics: Option<wgpu::Buffer>,
    #[cfg(not(target_arch = "wasm32"))]
    rb_metrics_cap: usize,
}

impl AtlasGpuEncoder {
    /// Pre-compile `atlas_gpu_encode.wgsl` pipelines and allocate reusable GPU buffers.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::with_capacity(device, INITIAL_ENC_CAP)
    }

    /// Pre-compile pipelines with buffers pre-sized for `initial_splats` input Gaussians.
    pub fn with_capacity(device: &wgpu::Device, initial_splats: usize) -> Self {
        let cap_splats = initial_splats.clamp(INITIAL_ENC_CAP, MAX_RECORDS as usize);

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-atlas-gpu-encode-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<GpuEncodeParams>() as u64),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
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
            label: Some("subwsp-atlas-gpu-encode-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-atlas-gpu-encode-shader"),
            source: wgpu::ShaderSource::Wgsl(ATLAS_GPU_ENCODE_WGSL.into()),
        });
        let mk = |ep: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(ep),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let clear_pipeline = mk("clear_cells");
        let voxelize_pipeline = mk("voxelize_and_metrics");
        let boundary_pipeline = mk("classify_boundary_cells");
        let boost_pipeline = mk("apply_boundary_boost");

        let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-gpu-encode-params"),
            size: size_of::<GpuEncodeParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let gaussians_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-in",
            checked_buf_bytes(cap_splats, size_of::<GpuInputGaussian>()),
            wgpu::BufferUsages::COPY_DST,
        );
        let cell_counts_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-counts",
            checked_buf_bytes(MAX_GRID_CELLS, 4),
            wgpu::BufferUsages::COPY_SRC,
        );
        let cell_boundary_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-boundary",
            checked_buf_bytes(MAX_GRID_CELLS, 4),
            wgpu::BufferUsages::COPY_SRC,
        );
        let metrics_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-metrics",
            checked_buf_bytes(cap_splats, size_of::<GpuSplatMetrics>()),
            wgpu::BufferUsages::COPY_SRC,
        );

        let bg = Self::build_bg(
            device,
            &bgl,
            &params_buf,
            &gaussians_buf,
            &cell_counts_buf,
            &cell_boundary_buf,
            &metrics_buf,
        );

        #[cfg(not(target_arch = "wasm32"))]
        let rb_counts = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-gpu-encode-rb-counts"),
            size: checked_buf_bytes(MAX_GRID_CELLS, 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        #[cfg(not(target_arch = "wasm32"))]
        let rb_boundary = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-atlas-gpu-encode-rb-boundary"),
            size: checked_buf_bytes(MAX_GRID_CELLS, 4),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Self {
            device: device.clone(),
            bgl,
            clear_pipeline,
            voxelize_pipeline,
            boundary_pipeline,
            boost_pipeline,
            params_buf,
            gaussians_buf,
            cell_counts_buf,
            cell_boundary_buf,
            metrics_buf,
            bg,
            cap_splats,
            buffer_generation: 0,
            input_scratch: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            rb_counts,
            #[cfg(not(target_arch = "wasm32"))]
            rb_boundary,
            #[cfg(not(target_arch = "wasm32"))]
            rb_metrics: None,
            #[cfg(not(target_arch = "wasm32"))]
            rb_metrics_cap: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bg(
        device: &wgpu::Device,
        bgl: &wgpu::BindGroupLayout,
        params_buf: &wgpu::Buffer,
        gaussians_buf: &wgpu::Buffer,
        cell_counts_buf: &wgpu::Buffer,
        cell_boundary_buf: &wgpu::Buffer,
        metrics_buf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-atlas-gpu-encode-bg"),
            layout: bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: gaussians_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cell_counts_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cell_boundary_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: metrics_buf.as_entire_binding(),
                },
            ],
        })
    }

    #[inline]
    fn validate_device(&self, device: &wgpu::Device) -> Result<(), WgpuError> {
        if device != &self.device {
            return Err(WgpuError::InvalidInput(
                "wgpu::Device does not match the device that created this AtlasGpuEncoder",
            ));
        }
        Ok(())
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, count: usize) {
        if count <= self.cap_splats {
            return;
        }
        let new_cap = count
            .checked_next_power_of_two()
            .unwrap_or(count)
            .min(MAX_RECORDS as usize);
        self.gaussians_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-in",
            checked_buf_bytes(new_cap, size_of::<GpuInputGaussian>()),
            wgpu::BufferUsages::COPY_DST,
        );
        self.metrics_buf = create_storage_buf(
            device,
            "subwsp-atlas-gpu-encode-metrics",
            checked_buf_bytes(new_cap, size_of::<GpuSplatMetrics>()),
            wgpu::BufferUsages::COPY_SRC,
        );
        self.bg = Self::build_bg(
            device,
            &self.bgl,
            &self.params_buf,
            &self.gaussians_buf,
            &self.cell_counts_buf,
            &self.cell_boundary_buf,
            &self.metrics_buf,
        );
        self.cap_splats = new_cap;
        self.buffer_generation += 1;
    }

    /// Execute GPU Stage 1–2 voxelization, 6-neighbor boundary classification, importance
    /// scoring, and spherical rank key generation on `splats`.
    pub fn dispatch_stage12_on_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        let _ = self.submit_stage12(
            device,
            queue,
            splats,
            opts,
            #[cfg(not(target_arch = "wasm32"))]
            false,
        )?;
        Ok(&self.metrics_buf)
    }

    fn submit_stage12(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
        #[cfg(not(target_arch = "wasm32"))] copy_to_readback: bool,
    ) -> Result<(u32, Option<wgpu::SubmissionIndex>), WgpuError> {
        self.validate_device(device)?;
        if splats.is_empty() {
            return Err(WgpuError::InvalidInput("input splat slice is empty"));
        }
        if splats.len() > MAX_RECORDS as usize {
            return Err(WgpuError::InvalidInput("splat count exceeds MAX_RECORDS"));
        }

        let grid_res = opts.grid_resolution.clamp(4, MAX_GRID_RES);
        let total_cells = grid_res * grid_res * grid_res;
        let count = splats.len() as u32;

        // Compute object AABB + bounding center/radius.
        let mut min_p = [f32::INFINITY; 3];
        let mut max_p = [f32::NEG_INFINITY; 3];
        for g in splats {
            for a in 0..3 {
                let v = if g.pos[a].is_finite() { g.pos[a] } else { 0.0 };
                min_p[a] = min_p[a].min(v);
                max_p[a] = max_p[a].max(v);
            }
        }
        let center = [
            0.5 * (min_p[0] + max_p[0]),
            0.5 * (min_p[1] + max_p[1]),
            0.5 * (min_p[2] + max_p[2]),
        ];
        let mut max_r2 = 0.0f32;
        for g in splats {
            let dx = g.pos[0] - center[0];
            let dy = g.pos[1] - center[1];
            let dz = g.pos[2] - center[2];
            max_r2 = max_r2.max(dx * dx + dy * dy + dz * dz);
        }
        let inv_radius = if max_r2 > 1e-20 {
            1.0 / max_r2.sqrt()
        } else {
            0.0
        };
        let inv_ext = [
            if max_p[0] > min_p[0] {
                1.0 / (max_p[0] - min_p[0])
            } else {
                0.0
            },
            if max_p[1] > min_p[1] {
                1.0 / (max_p[1] - min_p[1])
            } else {
                0.0
            },
            if max_p[2] > min_p[2] {
                1.0 / (max_p[2] - min_p[2])
            } else {
                0.0
            },
        ];

        self.ensure_capacity(device, splats.len());
        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback
            && (self.rb_metrics.is_none() || splats.len() > self.rb_metrics_cap)
        {
            let new_cap = splats
                .len()
                .checked_next_power_of_two()
                .unwrap_or(splats.len())
                .min(MAX_RECORDS as usize);
            self.rb_metrics = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subwsp-atlas-gpu-encode-rb-metrics"),
                size: checked_buf_bytes(new_cap, size_of::<GpuSplatMetrics>()),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }));
            self.rb_metrics_cap = new_cap;
        }

        self.input_scratch.clear();
        self.input_scratch.reserve(splats.len());
        for g in splats {
            self.input_scratch.push(GpuInputGaussian::from(g));
        }

        let total_wg = count.div_ceil(ENC_WG_SIZE);
        let wg_x = total_wg.min(MAX_WG_PER_DIM);
        let wg_y = total_wg.div_ceil(wg_x);
        let row_stride = wg_x * ENC_WG_SIZE;
        let cell_wg = total_cells.div_ceil(ENC_WG_SIZE);

        let params = GpuEncodeParams {
            splat_count: count,
            grid_res,
            total_cells,
            dispatch_row_stride: row_stride,
            bbox_min: [min_p[0], min_p[1], min_p[2], 0.0],
            inv_extent: [inv_ext[0], inv_ext[1], inv_ext[2], 0.0],
            center_inv_radius: [center[0], center[1], center[2], inv_radius],
            silhouette_weight: opts.silhouette_weight.max(0.0),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };

        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        queue.write_buffer(&self.gaussians_buf, 0, bytemuck::cast_slice(&self.input_scratch));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-atlas-gpu-encode-encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-enc-clear"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.clear_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(cell_wg, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-enc-voxelize"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.voxelize_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-enc-boundary"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.boundary_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(cell_wg, 1, 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-enc-boost"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.boost_pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        #[cfg(not(target_arch = "wasm32"))]
        if copy_to_readback {
            let cell_bytes = checked_buf_bytes(total_cells as usize, 4);
            let metric_bytes = checked_buf_bytes(splats.len(), size_of::<GpuSplatMetrics>());
            let rb_m = self.rb_metrics.as_ref().ok_or(WgpuError::ReadbackFailed(
                "encoder metrics readback buffer missing",
            ))?;
            encoder.copy_buffer_to_buffer(&self.cell_counts_buf, 0, &self.rb_counts, 0, cell_bytes);
            encoder.copy_buffer_to_buffer(
                &self.cell_boundary_buf,
                0,
                &self.rb_boundary,
                0,
                cell_bytes,
            );
            encoder.copy_buffer_to_buffer(&self.metrics_buf, 0, rb_m, 0, metric_bytes);
        }

        let sub = queue.submit(std::iter::once(encoder.finish()));
        Ok((total_cells, Some(sub)))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn map_and_read<T: Pod>(
        device: &wgpu::Device,
        buf: &wgpu::Buffer,
        len: usize,
        sub: Option<&wgpu::SubmissionIndex>,
    ) -> Result<Vec<T>, WgpuError> {
        let byte_len = checked_buf_bytes(len, size_of::<T>());
        let slice = buf.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        if let Some(s) = sub {
            device.poll(wgpu::Maintain::WaitForSubmissionIndex(s.clone()));
        } else {
            device.poll(wgpu::Maintain::Wait);
        }
        let res = match rx.try_recv() {
            Ok(r) => Ok(r),
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                device.poll(wgpu::Maintain::Wait);
                rx.recv()
                    .map_err(|_| WgpuError::ReadbackFailed("buffer map callback dropped"))
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Err(WgpuError::ReadbackFailed("buffer map callback dropped"))
            }
        };
        match res {
            Ok(Ok(())) => {
                let data = slice.get_mapped_range();
                let typed: &[T] = bytemuck::cast_slice(&data);
                let out = typed[..len].to_vec();
                drop(data);
                buf.unmap();
                Ok(out)
            }
            Ok(Err(_)) => Err(WgpuError::ReadbackFailed("buffer map_async failed")),
            Err(e) => Err(e),
        }
    }

    /// Run GPU Stage 1–2 voxelization/boundary/spherical-key passes and read back the
    /// per-cell counts, boundary flags, and per-splat metrics.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn compute_stage12_metrics(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
    ) -> Result<GpuEncodeMetricsOutput, WgpuError> {
        let (total_cells, sub) = self.submit_stage12(device, queue, splats, opts, true)?;
        let cell_counts = Self::map_and_read::<u32>(
            &self.device,
            &self.rb_counts,
            total_cells as usize,
            sub.as_ref(),
        )?;
        let cell_boundary = Self::map_and_read::<u32>(
            &self.device,
            &self.rb_boundary,
            total_cells as usize,
            None,
        )?;
        let rb_m = self.rb_metrics.as_ref().ok_or(WgpuError::ReadbackFailed(
            "encoder metrics readback buffer missing",
        ))?;
        let metrics = Self::map_and_read::<GpuSplatMetrics>(&self.device, rb_m, splats.len(), None)?;
        Ok(GpuEncodeMetricsOutput {
            cell_counts,
            cell_boundary,
            metrics,
        })
    }

    /// GPU-accelerated AtlasLC (`WSA1`) encode using a caller-supplied [`FrameEncoder`].
    ///
    /// Executes Stage 1 voxelization, 6-neighbor silhouette classification, importance
    /// scoring, and Stage 2 spherical rank key generation on the GPU, then performs
    /// deterministic silhouette-preserving water-filling + 2D rank ordering + Stage 3
    /// `WSA1` packing via [`pack_indexed_atlas_with`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn encode_gaussians_with<E: FrameEncoder>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
        encoder: &mut E,
    ) -> Result<(Vec<u8>, AtlasInfo), WgpuError> {
        let gpu = self.compute_stage12_metrics(device, queue, splats, opts)?;
        let n = splats.len();
        let target = opts
            .target_splats
            .map(|t| (t as usize).clamp(1, n))
            .unwrap_or_else(|| {
                ((n as f32 * opts.retention_ratio).round() as usize).clamp(1, n)
            });

        let kept_indices = if target >= n {
            (0..n).collect::<Vec<usize>>()
        } else {
            water_fill_select_from_gpu(&gpu, target, opts.min_per_boundary_cell)
        };

        let (width, height) = choose_atlas_dimensions(kept_indices.len());
        let order = spherical_order_from_gpu_metrics(&kept_indices, &gpu.metrics, width, height);

        let (bytes, mut info) =
            pack_indexed_atlas_with(splats, &order, width, height, opts, encoder)
                .map_err(|_| WgpuError::InvalidInput("pack_indexed_atlas_with failed"))?;

        let occupied_cells = gpu.cell_counts.iter().filter(|&&c| c > 0).count() as u32;
        let boundary_total = gpu.cell_boundary.iter().filter(|&&b| b != 0).count() as u32;
        let mut retained_boundary = vec![false; gpu.cell_boundary.len()];
        for &idx in &order {
            let cid = gpu.metrics[idx].cell_id as usize;
            if gpu.cell_boundary[cid] != 0 {
                retained_boundary[cid] = true;
            }
        }
        info.input_splat_count = n as u32;
        info.kept_splat_count = order.len() as u32;
        info.occupied_cells = occupied_cells;
        info.boundary_cells_total = boundary_total;
        info.boundary_cells_retained = retained_boundary.into_iter().filter(|&b| b).count() as u32;
        Ok((bytes, info))
    }

    /// GPU-accelerated AtlasLC encode for `PlaneCodec::Rans` / `PlaneCodec::Raw` (zero Zstd dep).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn encode_gaussians_no_zstd(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        splats: &[Gaussian3D],
        opts: &AtlasOptions,
    ) -> Result<(Vec<u8>, AtlasInfo), WgpuError> {
        let mut codec = NoZstdCodec;
        self.encode_gaussians_with(device, queue, splats, opts, &mut codec)
    }

    /// GPU-resident metrics buffer written by [`Self::dispatch_stage12_on_gpu`].
    #[inline]
    pub fn metrics_buffer(&self) -> &wgpu::Buffer {
        &self.metrics_buf
    }

    /// Monotonic counter incremented only when GPU buffers grow (`0` after construction).
    #[inline]
    pub fn buffer_generation(&self) -> u64 {
        self.buffer_generation
    }
}

/// Deterministic silhouette-preserving water-filling using GPU-computed cell histograms,
/// boundary flags, and boosted importance scores.
#[cfg(not(target_arch = "wasm32"))]
fn water_fill_select_from_gpu(
    gpu: &GpuEncodeMetricsOutput,
    target: usize,
    min_per_boundary_cell: u32,
) -> Vec<usize> {
    let total_cells = gpu.cell_counts.len();
    let n = gpu.metrics.len();

    // Build flat CSR buckets per cell.
    let mut offsets = vec![0usize; total_cells + 1];
    for c in 0..total_cells {
        offsets[c + 1] = offsets[c] + gpu.cell_counts[c] as usize;
    }
    let mut cursor = offsets[..total_cells].to_vec();
    let mut buckets = vec![0usize; n];
    for (i, m) in gpu.metrics.iter().enumerate() {
        let cid = m.cell_id as usize;
        let pos = cursor[cid];
        buckets[pos] = i;
        cursor[cid] = pos + 1;
    }

    let mut alloc = vec![0usize; total_cells];
    let mut remaining = target;
    let min_b = min_per_boundary_cell as usize;

    // Step 1: Guarantee at least `min_per_boundary_cell` for every occupied exterior cell.
    if min_b > 0 {
        let mut boundary_cells: Vec<usize> = (0..total_cells)
            .filter(|&c| gpu.cell_counts[c] > 0 && gpu.cell_boundary[c] != 0)
            .collect();
        if boundary_cells.len() * min_b <= remaining {
            for &c in &boundary_cells {
                let take = min_b.min(gpu.cell_counts[c] as usize);
                alloc[c] = take;
                remaining -= take;
            }
        } else {
            // Budget smaller than all boundary cells: prioritize boundary cells by max importance.
            boundary_cells.sort_unstable_by(|&a, &b| {
                let ma = buckets[offsets[a]..offsets[a + 1]]
                    .iter()
                    .map(|&i| gpu.metrics[i].importance)
                    .fold(0.0f32, f32::max);
                let mb = buckets[offsets[b]..offsets[b + 1]]
                    .iter()
                    .map(|&i| gpu.metrics[i].importance)
                    .fold(0.0f32, f32::max);
                mb.total_cmp(&ma).then_with(|| a.cmp(&b))
            });
            for &c in &boundary_cells {
                if remaining == 0 {
                    break;
                }
                alloc[c] = 1;
                remaining -= 1;
            }
        }
    }

    // Step 2: Proportional water-filling of remaining budget across cells with spare capacity.
    while remaining > 0 {
        let total_spare: usize = (0..total_cells)
            .map(|c| (gpu.cell_counts[c] as usize).saturating_sub(alloc[c]))
            .sum();
        if total_spare == 0 {
            break;
        }
        let mut assigned_any = false;
        let round_rem = remaining;
        for c in 0..total_cells {
            let spare = (gpu.cell_counts[c] as usize).saturating_sub(alloc[c]);
            if spare == 0 || remaining == 0 {
                continue;
            }
            let add = ((spare as u64 * round_rem as u64) / total_spare as u64) as usize;
            let take = add.min(spare).min(remaining);
            if take > 0 {
                alloc[c] += take;
                remaining -= take;
                assigned_any = true;
            }
        }
        if !assigned_any {
            for c in 0..total_cells {
                if remaining == 0 {
                    break;
                }
                if alloc[c] < gpu.cell_counts[c] as usize {
                    alloc[c] += 1;
                    remaining -= 1;
                }
            }
        }
    }

    // Step 3: Select top-k per cell via O(cell_len) partial selection.
    let mut kept = Vec::with_capacity(target);
    for c in 0..total_cells {
        let k = alloc[c];
        if k == 0 {
            continue;
        }
        let slice = &mut buckets[offsets[c]..offsets[c + 1]];
        if k < slice.len() {
            slice.select_nth_unstable_by(k - 1, |&a, &b| {
                gpu.metrics[b]
                    .importance
                    .total_cmp(&gpu.metrics[a].importance)
                    .then_with(|| a.cmp(&b))
            });
            kept.extend_from_slice(&slice[..k]);
        } else {
            kept.extend_from_slice(slice);
        }
    }
    kept
}

/// Deterministic collision-free 1-to-1 spherical 2D rank ordering using GPU-computed
/// `(r_q14, theta_q14, phi_q14)` keys.
#[cfg(not(target_arch = "wasm32"))]
fn spherical_order_from_gpu_metrics(
    kept: &[usize],
    metrics: &[GpuSplatMetrics],
    width: u32,
    height: u32,
) -> Vec<usize> {
    let w = width as usize;
    let h = height as usize;
    let n = kept.len();
    if n <= 1 {
        return kept.to_vec();
    }

    // Pack (r_14, theta_14, phi_14, idx_22) or sort (r, theta, phi, orig_idx) in 4 radial shells.
    let shells = if h >= 32 { 4usize } else { 1usize };
    let mut items: Vec<(u32, u32, u32, usize)> = kept
        .iter()
        .map(|&idx| {
            let m = metrics[idx];
            let theta = (m.sph_theta_phi >> 14) & 0x3fff;
            let phi = m.sph_theta_phi & 0x3fff;
            (m.sph_r, theta, phi, idx)
        })
        .collect();

    if shells > 1 {
        items.sort_unstable_by_key(|&(r, theta, phi, idx)| (r, theta, phi, idx));
    }

    let mut row_idx = 0usize;
    for s in 0..shells {
        let start = (s * n) / shells;
        let end = ((s + 1) * n) / shells;
        let shell = &mut items[start..end];
        // Sort by polar angle `theta` within each radial shell.
        shell.sort_unstable_by_key(|&(r, theta, phi, idx)| (theta, r, phi, idx));
        // Within each `w`-wide latitudinal row, sort by azimuth `phi` (boustrophedon scan).
        for chunk in shell.chunks_mut(w) {
            if (row_idx & 1) == 0 {
                chunk.sort_unstable_by_key(|&(r, theta, phi, idx)| (phi, r, theta, idx));
            } else {
                chunk.sort_unstable_by_key(|&(r, theta, phi, idx)| (u32::MAX - phi, r, theta, idx));
            }
            row_idx += 1;
        }
    }

    items.into_iter().map(|(_, _, _, idx)| idx).collect()
}
