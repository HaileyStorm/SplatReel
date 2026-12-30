//! Portable `wgpu` WGSL GPU compute reconstructor for WindSplat (`WSP6`) frames.
//!
//! Takes the CPU-prepared [`ComputeSite`] and [`ComputePatch`] slices produced by
//! [`sub_windsplat_core::ComputeInput::prepare`] and executes the full reconstruction
//! pipeline on the GPU using baseline portable WGSL (zero subgroup requirements, zero
//! decoupled-lookback spin-waits — runs identically across Vulkan, Metal, DX12, and WebGPU):
//!
//! 1. **Stage 1 (`site_scan.wgsl` + `array_scan.wgsl`)** — hierarchical reduce-scan-add
//!    segmented prefix scans for `slope` (`dx`, `dy`) and `depth` (`z`) over base sites
//!    (`0..split`) and then ink sites (`split..count`). Temporal `reference != 0` resets
//!    slope runs only, preserving exact depth continuity.
//! 2. **Stage 2 (`radix.wgsl` + `array_scan.wgsl`)** — 19-bit stable LSD radix sort
//!    (`7 + 7 + 5` bits, 128 bins) over compact 8-byte `(key, idx)` pairs using
//!    deterministic 4 KiB shared-memory bitmasks, leaving 24-byte `ComputeSite` stationary.
//! 3. **Stage 3 (`pack.wgsl`)** — deterministic last-wins `ComputePatch` replacement replay
//!    via `atomicMax` and direct packing into a 16-byte-per-splat `array<vec4<u32>>`
//!    GPU-resident storage buffer (`STORAGE | COPY_SRC | VERTEX`).

use std::fmt;
use std::mem::{align_of, size_of};
use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use sub_windsplat_core::{ComputeFrame, ComputePatch, ComputeSite, MAX_RECORDS};

/// Stage 1 WGSL source: segmented inclusive scan over `ComputeSite` slopes and depths.
pub const SITE_SCAN_WGSL: &str = include_str!("shaders/site_scan.wgsl");
/// Hierarchical array prefix scan WGSL source (monoid & u32 exclusive/inclusive).
pub const ARRAY_SCAN_WGSL: &str = include_str!("shaders/array_scan.wgsl");
/// Stage 2 WGSL source: 19-bit stable LSD radix sort (`7 + 7 + 5` bits).
pub const RADIX_WGSL: &str = include_str!("shaders/radix.wgsl");
/// Stage 3 WGSL source: deterministic last-wins `ComputePatch` replay and `Point` pack.
pub const PACK_WGSL: &str = include_str!("shaders/pack.wgsl");

/// All WGSL shader modules bundled in this crate (`(filename, source)`).
pub const SHADER_MODULES: &[(&str, &str)] = &[
    ("site_scan.wgsl", SITE_SCAN_WGSL),
    ("array_scan.wgsl", ARRAY_SCAN_WGSL),
    ("radix.wgsl", RADIX_WGSL),
    ("pack.wgsl", PACK_WGSL),
];

const WG_SIZE: u32 = 256;
const MAX_PARAM_SLOTS: usize = 64;

const _: () = {
    assert!(size_of::<ComputeSite>() == 24);
    assert!(align_of::<ComputeSite>() == 4);
    assert!(size_of::<ComputePatch>() == 8);
    assert!(align_of::<ComputePatch>() == 4);
};

/// Error returned by [`WgpuReconstructor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WgpuError {
    /// Caller-supplied frame slices or metadata failed validation.
    InvalidInput(&'static str),
    /// GPU staging buffer readback failed.
    ReadbackFailed(&'static str),
}

impl fmt::Display for WgpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid GPU compute input: {msg}"),
            Self::ReadbackFailed(msg) => write!(f, "GPU readback failed: {msg}"),
        }
    }
}

impl std::error::Error for WgpuError {}

/// Borrowed frame payload produced by [`sub_windsplat_core::ComputeInput::prepare`].
#[derive(Clone, Copy, Debug)]
pub struct ComputeFrameRef<'a> {
    /// Prepared 24-byte GPU site descriptors (`sites.len() >= frame.count`).
    pub sites: &'a [ComputeSite],
    /// Tie-break painter-order replacement patches (`patches.len() >= frame.patches`).
    pub patches: &'a [ComputePatch],
    /// Frame metadata returned by `ComputeInput::prepare`.
    pub frame: ComputeFrame,
    /// Must match the `device_depth` flag passed to `ComputeInput::prepare`.
    pub device_depth: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ScanParams {
    offset: u32,
    len: u32,
    mode: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ArrayScanParams {
    len: u32,
    mode: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RadixParams {
    n: u32,
    shift: u32,
    mask: u32,
    num_tiles: u32,
    device_depth: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PackParams {
    n: u32,
    patch_count: u32,
    _pad0: u32,
    _pad1: u32,
}

struct Pipelines {
    site_scan_bgl: wgpu::BindGroupLayout,
    site_scan_local: wgpu::ComputePipeline,
    site_scan_apply: wgpu::ComputePipeline,

    array_scan_bgl: wgpu::BindGroupLayout,
    array_scan_local: wgpu::ComputePipeline,
    array_scan_add: wgpu::ComputePipeline,

    radix_bgl: wgpu::BindGroupLayout,
    init_keys: wgpu::ComputePipeline,
    radix_histogram: wgpu::ComputePipeline,
    radix_scatter: wgpu::ComputePipeline,

    pack_bgl: wgpu::BindGroupLayout,
    patch_mark: wgpu::ComputePipeline,
    patch_apply: wgpu::ComputePipeline,
    pack_points: wgpu::ComputePipeline,
}

struct Buffers {
    site_cap: usize,
    patch_cap: usize,
    anchor_cap: usize,

    sites: wgpu::Buffer,
    patches: wgpu::Buffer,
    anchor_surfaces: wgpu::Buffer,
    surfaces: wgpu::Buffer,
    patch_win: wgpu::Buffer,
    output: wgpu::Buffer,
    #[cfg(not(target_arch = "wasm32"))]
    readback: wgpu::Buffer,

    bg_site_scan: wgpu::BindGroup,
    bg_array_block_sums: wgpu::BindGroup,
    bg_array_tile_hists: wgpu::BindGroup,
    bg_array_lvl1: wgpu::BindGroup,
    bg_array_lvl2: wgpu::BindGroup,
    bg_radix_a_to_b: wgpu::BindGroup,
    bg_radix_b_to_a: wgpu::BindGroup,
    bg_pack: wgpu::BindGroup,
}

struct ParamWriter<'a> {
    staging: &'a mut Vec<u8>,
    stride: u32,
}

impl ParamWriter<'_> {
    fn push<T: Pod>(&mut self, value: &T) -> u32 {
        let offset = self.staging.len() as u32;
        let bytes = bytemuck::bytes_of(value);
        debug_assert!(bytes.len() <= self.stride as usize);
        self.staging.extend_from_slice(bytes);
        self.staging.resize(offset as usize + self.stride as usize, 0);
        debug_assert!(
            self.staging.len() <= MAX_PARAM_SLOTS * self.stride as usize,
            "exceeded MAX_PARAM_SLOTS uniform ring capacity"
        );
        offset
    }
}

/// Reusable `wgpu` GPU compute reconstructor for `WSP6` frames.
///
/// Pre-compiles all WGSL compute pipelines once in [`Self::new`] and reuses GPU
/// scratch/output buffers across frames with zero per-frame shader compilation.
pub struct WgpuReconstructor {
    pipelines: Pipelines,
    param_stride: u32,
    param_buf: wgpu::Buffer,
    param_staging: Vec<u8>,
    buffers: Buffers,
    anchor_count: u32,
    last_count: u32,
}

fn uniform_entry(binding: u32, size: usize) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: true,
            min_binding_size: BufferSize::new(size as u64),
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

type BufferSize = NonZeroU64;

fn param_binding(buffer: &wgpu::Buffer, size: usize) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset: 0,
        size: BufferSize::new(size as u64),
    })
}

fn create_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn create_storage_buf(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    extra_usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | extra_usage,
        mapped_at_creation: false,
    })
}

fn sites_as_bytes(sites: &[ComputeSite]) -> &[u8] {
    // SAFETY: `ComputeSite` is `#[repr(C)]` with 6 `u32` fields (size 24, align 4, no padding).
    unsafe { std::slice::from_raw_parts(sites.as_ptr().cast::<u8>(), std::mem::size_of_val(sites)) }
}

fn patches_as_bytes(patches: &[ComputePatch]) -> &[u8] {
    // SAFETY: `ComputePatch` is `#[repr(C)]` with 2 `u32` fields (size 8, align 4, no padding).
    unsafe {
        std::slice::from_raw_parts(
            patches.as_ptr().cast::<u8>(),
            std::mem::size_of_val(patches),
        )
    }
}

impl WgpuReconstructor {
    /// Pre-compile all WGSL compute pipelines and allocate initial reusable buffers.
    pub fn new(device: &wgpu::Device) -> Self {
        let param_stride = device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(256);

        let param_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-params"),
            size: (MAX_PARAM_SLOTS as u64) * u64::from(param_stride),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let site_scan_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-site-scan"),
            source: wgpu::ShaderSource::Wgsl(SITE_SCAN_WGSL.into()),
        });
        let array_scan_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-array-scan"),
            source: wgpu::ShaderSource::Wgsl(ARRAY_SCAN_WGSL.into()),
        });
        let radix_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-radix"),
            source: wgpu::ShaderSource::Wgsl(RADIX_WGSL.into()),
        });
        let pack_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subwsp-pack"),
            source: wgpu::ShaderSource::Wgsl(PACK_WGSL.into()),
        });

        let site_scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-site-scan-bgl"),
            entries: &[
                uniform_entry(0, size_of::<ScanParams>()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let site_scan_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-site-scan-pl"),
            bind_group_layouts: &[&site_scan_bgl],
            push_constant_ranges: &[],
        });

        let array_scan_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-array-scan-bgl"),
            entries: &[
                uniform_entry(0, size_of::<ArrayScanParams>()),
                storage_entry(1, false),
                storage_entry(2, false),
            ],
        });
        let array_scan_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-array-scan-pl"),
            bind_group_layouts: &[&array_scan_bgl],
            push_constant_ranges: &[],
        });

        let radix_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-radix-bgl"),
            entries: &[
                uniform_entry(0, size_of::<RadixParams>()),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
            ],
        });
        let radix_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-radix-pl"),
            bind_group_layouts: &[&radix_bgl],
            push_constant_ranges: &[],
        });

        let pack_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subwsp-pack-bgl"),
            entries: &[
                uniform_entry(0, size_of::<PackParams>()),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });
        let pack_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subwsp-pack-pl"),
            bind_group_layouts: &[&pack_bgl],
            push_constant_ranges: &[],
        });

        let pipelines = Pipelines {
            site_scan_local: create_pipeline(
                device,
                "subwsp-site-scan-local",
                &site_scan_pl,
                &site_scan_mod,
                "site_scan_local",
            ),
            site_scan_apply: create_pipeline(
                device,
                "subwsp-site-scan-apply",
                &site_scan_pl,
                &site_scan_mod,
                "site_scan_apply",
            ),
            site_scan_bgl,

            array_scan_local: create_pipeline(
                device,
                "subwsp-array-scan-local",
                &array_scan_pl,
                &array_scan_mod,
                "array_scan_local",
            ),
            array_scan_add: create_pipeline(
                device,
                "subwsp-array-scan-add",
                &array_scan_pl,
                &array_scan_mod,
                "array_scan_add",
            ),
            array_scan_bgl,

            init_keys: create_pipeline(
                device,
                "subwsp-init-keys",
                &radix_pl,
                &radix_mod,
                "init_keys",
            ),
            radix_histogram: create_pipeline(
                device,
                "subwsp-radix-histogram",
                &radix_pl,
                &radix_mod,
                "radix_histogram",
            ),
            radix_scatter: create_pipeline(
                device,
                "subwsp-radix-scatter",
                &radix_pl,
                &radix_mod,
                "radix_scatter",
            ),
            radix_bgl,

            patch_mark: create_pipeline(
                device,
                "subwsp-patch-mark",
                &pack_pl,
                &pack_mod,
                "patch_mark",
            ),
            patch_apply: create_pipeline(
                device,
                "subwsp-patch-apply",
                &pack_pl,
                &pack_mod,
                "patch_apply",
            ),
            pack_points: create_pipeline(
                device,
                "subwsp-pack-points",
                &pack_pl,
                &pack_mod,
                "pack_points",
            ),
            pack_bgl,
        };

        let buffers = Self::allocate_buffers(device, &pipelines, &param_buf, 256, 64, 256, None);

        Self {
            pipelines,
            param_stride,
            param_buf,
            param_staging: Vec::with_capacity(MAX_PARAM_SLOTS * param_stride as usize),
            buffers,
            anchor_count: 0,
            last_count: 0,
        }
    }

    fn allocate_buffers(
        device: &wgpu::Device,
        pipelines: &Pipelines,
        param_buf: &wgpu::Buffer,
        site_cap: usize,
        patch_cap: usize,
        anchor_cap: usize,
        existing_anchor: Option<wgpu::Buffer>,
    ) -> Buffers {
        let site_cap = site_cap.max(1);
        let patch_cap = patch_cap.max(1);
        let anchor_cap = anchor_cap.max(1);
        let num_tiles = site_cap.div_ceil(WG_SIZE as usize).max(1);
        let tile_hist_elems = (128 * num_tiles).max(1);
        let lvl1_elems = tile_hist_elems.div_ceil(WG_SIZE as usize).max(1);
        let lvl2_elems = lvl1_elems.div_ceil(WG_SIZE as usize).max(1);

        let sites = create_storage_buf(
            device,
            "subwsp-sites",
            (site_cap * size_of::<ComputeSite>()) as u64,
            wgpu::BufferUsages::COPY_DST,
        );
        let patches = create_storage_buf(
            device,
            "subwsp-patches",
            (patch_cap * size_of::<ComputePatch>()) as u64,
            wgpu::BufferUsages::COPY_DST,
        );
        let anchor_surfaces = existing_anchor.unwrap_or_else(|| {
            create_storage_buf(
                device,
                "subwsp-anchor-surfaces",
                (anchor_cap * 4) as u64,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            )
        });
        let surfaces = create_storage_buf(
            device,
            "subwsp-surfaces",
            (site_cap * 4) as u64,
            wgpu::BufferUsages::COPY_SRC,
        );
        let scan_vals = create_storage_buf(
            device,
            "subwsp-scan-vals",
            (site_cap * 4) as u64,
            wgpu::BufferUsages::empty(),
        );
        let block_sums = create_storage_buf(
            device,
            "subwsp-block-sums",
            (num_tiles * 4) as u64,
            wgpu::BufferUsages::empty(),
        );
        let lvl1 = create_storage_buf(
            device,
            "subwsp-scan-lvl1",
            (lvl1_elems * 4) as u64,
            wgpu::BufferUsages::empty(),
        );
        let lvl2 = create_storage_buf(
            device,
            "subwsp-scan-lvl2",
            (lvl2_elems * 4) as u64,
            wgpu::BufferUsages::empty(),
        );
        let lvl3 = create_storage_buf(
            device,
            "subwsp-scan-lvl3",
            16,
            wgpu::BufferUsages::empty(),
        );
        let pairs_a = create_storage_buf(
            device,
            "subwsp-pairs-a",
            (site_cap * 8) as u64,
            wgpu::BufferUsages::empty(),
        );
        let pairs_b = create_storage_buf(
            device,
            "subwsp-pairs-b",
            (site_cap * 8) as u64,
            wgpu::BufferUsages::empty(),
        );
        let tile_hists = create_storage_buf(
            device,
            "subwsp-tile-hists",
            (tile_hist_elems * 4) as u64,
            wgpu::BufferUsages::empty(),
        );
        let patch_win = create_storage_buf(
            device,
            "subwsp-patch-win",
            (site_cap * 4) as u64,
            wgpu::BufferUsages::COPY_DST,
        );
        let output = create_storage_buf(
            device,
            "subwsp-output",
            (site_cap * 16) as u64,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::VERTEX,
        );
        #[cfg(not(target_arch = "wasm32"))]
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subwsp-readback"),
            size: ((site_cap * 16) as u64).max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg_site_scan = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-bg-site-scan"),
            layout: &pipelines.site_scan_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_binding(param_buf, size_of::<ScanParams>()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sites.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: anchor_surfaces.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: surfaces.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: scan_vals.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: block_sums.as_entire_binding(),
                },
            ],
        });

        let mk_array_bg = |label: &str, data: &wgpu::Buffer, sums: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipelines.array_scan_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_binding(param_buf, size_of::<ArrayScanParams>()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: data.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sums.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_array_block_sums = mk_array_bg("subwsp-bg-array-block-sums", &block_sums, &lvl1);
        let bg_array_tile_hists = mk_array_bg("subwsp-bg-array-tile-hists", &tile_hists, &lvl1);
        let bg_array_lvl1 = mk_array_bg("subwsp-bg-array-lvl1", &lvl1, &lvl2);
        let bg_array_lvl2 = mk_array_bg("subwsp-bg-array-lvl2", &lvl2, &lvl3);

        let mk_radix_bg = |label: &str, pairs_in: &wgpu::Buffer, pairs_out: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &pipelines.radix_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_binding(param_buf, size_of::<RadixParams>()),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: sites.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: surfaces.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pairs_in.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: pairs_out.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: tile_hists.as_entire_binding(),
                    },
                ],
            })
        };

        let bg_radix_a_to_b = mk_radix_bg("subwsp-bg-radix-a-to-b", &pairs_a, &pairs_b);
        let bg_radix_b_to_a = mk_radix_bg("subwsp-bg-radix-b-to-a", &pairs_b, &pairs_a);

        let bg_pack = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("subwsp-bg-pack"),
            layout: &pipelines.pack_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: param_binding(param_buf, size_of::<PackParams>()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sites.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: surfaces.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: patches.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: patch_win.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: pairs_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: output.as_entire_binding(),
                },
            ],
        });

        Buffers {
            site_cap,
            patch_cap,
            anchor_cap,
            sites,
            patches,
            anchor_surfaces,
            surfaces,
            patch_win,
            output,
            #[cfg(not(target_arch = "wasm32"))]
            readback,
            bg_site_scan,
            bg_array_block_sums,
            bg_array_tile_hists,
            bg_array_lvl1,
            bg_array_lvl2,
            bg_radix_a_to_b,
            bg_radix_b_to_a,
            bg_pack,
        }
    }

    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        sites_need: usize,
        patches_need: usize,
        is_key: bool,
    ) {
        let need_site_grow = sites_need > self.buffers.site_cap;
        let need_patch_grow = patches_need > self.buffers.patch_cap;
        let need_anchor_grow = is_key && sites_need > self.buffers.anchor_cap;
        if !need_site_grow && !need_patch_grow && !need_anchor_grow {
            return;
        }

        let new_site_cap = if need_site_grow {
            sites_need.next_power_of_two()
        } else {
            self.buffers.site_cap
        };
        let new_patch_cap = if need_patch_grow {
            patches_need.next_power_of_two()
        } else {
            self.buffers.patch_cap
        };
        let new_anchor_cap = if need_anchor_grow {
            sites_need.next_power_of_two()
        } else {
            self.buffers.anchor_cap
        };

        // Preserve existing anchor_surfaces buffer when growing scratch buffers on a delta frame!
        let preserved_anchor = if !is_key && !need_anchor_grow {
            let dummy = create_storage_buf(
                device,
                "subwsp-anchor-placeholder",
                16,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            );
            Some(std::mem::replace(&mut self.buffers.anchor_surfaces, dummy))
        } else {
            None
        };

        self.buffers = Self::allocate_buffers(
            device,
            &self.pipelines,
            &self.param_buf,
            new_site_cap,
            new_patch_cap,
            new_anchor_cap,
            preserved_anchor,
        );
    }

    fn push_param<T: Pod>(&mut self, value: &T) -> u32 {
        let offset = self.param_staging.len() as u32;
        let bytes = bytemuck::bytes_of(value);
        debug_assert!(bytes.len() <= self.param_stride as usize);
        self.param_staging.extend_from_slice(bytes);
        let target_len = offset as usize + self.param_stride as usize;
        self.param_staging.resize(target_len, 0);
        debug_assert!(
            self.param_staging.len() <= MAX_PARAM_SLOTS * self.param_stride as usize,
            "exceeded MAX_PARAM_SLOTS uniform ring capacity"
        );
        offset
    }

    /// Encode a hierarchical scan over `bg_lvl0` (`len` elements, `mode` in `0..=3`).
    fn encode_array_scan<'a>(
        pass: &mut wgpu::ComputePass<'a>,
        pipelines: &'a Pipelines,
        buffers: &'a Buffers,
        bg_lvl0: &'a wgpu::BindGroup,
        params: &mut ParamWriter<'_>,
        len: u32,
        mode: u32,
    ) {
        if len == 0 {
            return;
        }
        let b1 = len.div_ceil(WG_SIZE);
        let off0 = params.push(&ArrayScanParams {
            len,
            mode,
            _pad0: 0,
            _pad1: 0,
        });
        pass.set_pipeline(&pipelines.array_scan_local);
        pass.set_bind_group(0, bg_lvl0, &[off0]);
        pass.dispatch_workgroups(b1, 1, 1);

        if b1 > 1 {
            let upper_mode = if mode == 2 { 3 } else { mode };
            let b2 = b1.div_ceil(WG_SIZE);
            let off1 = params.push(&ArrayScanParams {
                len: b1,
                mode: upper_mode,
                _pad0: 0,
                _pad1: 0,
            });
            pass.set_pipeline(&pipelines.array_scan_local);
            pass.set_bind_group(0, &buffers.bg_array_lvl1, &[off1]);
            pass.dispatch_workgroups(b2, 1, 1);

            if b2 > 1 {
                let b3 = b2.div_ceil(WG_SIZE);
                debug_assert_eq!(b3, 1, "3-level scan supports up to 16,777,216 elements");
                let off2 = params.push(&ArrayScanParams {
                    len: b2,
                    mode: upper_mode,
                    _pad0: 0,
                    _pad1: 0,
                });
                pass.set_pipeline(&pipelines.array_scan_local);
                pass.set_bind_group(0, &buffers.bg_array_lvl2, &[off2]);
                pass.dispatch_workgroups(b3, 1, 1);

                pass.set_pipeline(&pipelines.array_scan_add);
                pass.set_bind_group(0, &buffers.bg_array_lvl1, &[off1]);
                pass.dispatch_workgroups(b2, 1, 1);
            }

            pass.set_pipeline(&pipelines.array_scan_add);
            pass.set_bind_group(0, bg_lvl0, &[off0]);
            pass.dispatch_workgroups(b1, 1, 1);
        }
    }

    fn encode_site_scan<'a>(
        pass: &mut wgpu::ComputePass<'a>,
        pipelines: &'a Pipelines,
        buffers: &'a Buffers,
        params: &mut ParamWriter<'_>,
        offset: u32,
        len: u32,
        mode: u32,
    ) {
        if len == 0 {
            return;
        }
        let num_blocks = len.div_ceil(WG_SIZE);
        let scan_off = params.push(&ScanParams {
            offset,
            len,
            mode,
            _pad: 0,
        });

        pass.set_pipeline(&pipelines.site_scan_local);
        pass.set_bind_group(0, &buffers.bg_site_scan, &[scan_off]);
        pass.dispatch_workgroups(num_blocks, 1, 1);

        if num_blocks > 1 {
            Self::encode_array_scan(
                pass,
                pipelines,
                buffers,
                &buffers.bg_array_block_sums,
                params,
                num_blocks,
                mode,
            );
        }

        pass.set_pipeline(&pipelines.site_scan_apply);
        pass.set_bind_group(0, &buffers.bg_site_scan, &[scan_off]);
        pass.dispatch_workgroups(num_blocks, 1, 1);
    }

    /// Validate frame counts, slice lengths, depth groups, patch indices, link indices,
    /// and anchor references before uploading to GPU buffers.
    fn validate_frame_input(
        input: &ComputeFrameRef<'_>,
        anchor_count: u32,
    ) -> Result<(), WgpuError> {
        let count = input.frame.count;
        let split = input.frame.split;
        let patch_count = input.frame.patches;

        if count > MAX_RECORDS {
            return Err(WgpuError::InvalidInput("frame count exceeds MAX_RECORDS"));
        }
        if patch_count > MAX_RECORDS {
            return Err(WgpuError::InvalidInput("patch count exceeds MAX_RECORDS"));
        }
        if split > count {
            return Err(WgpuError::InvalidInput("frame split exceeds count"));
        }
        if input.sites.len() < count as usize {
            return Err(WgpuError::InvalidInput("sites slice shorter than frame.count"));
        }
        if input.patches.len() < patch_count as usize {
            return Err(WgpuError::InvalidInput(
                "patches slice shorter than frame.patches",
            ));
        }
        if !input.frame.key && input.device_depth && anchor_count == 0 {
            return Err(WgpuError::InvalidInput(
                "delta frame with device_depth requires a prior keyframe reconstruction",
            ));
        }

        let active_sites = &input.sites[..count as usize];
        for (i, s) in active_sites.iter().enumerate() {
            if (s.shape & 0xff) >= 8 {
                return Err(WgpuError::InvalidInput("site depth group exceeds 7"));
            }
            let link = s.link & 0x00ff_ffff;
            if i < split as usize {
                if link != 0 {
                    return Err(WgpuError::InvalidInput("base site has non-zero link"));
                }
            } else if link > split {
                return Err(WgpuError::InvalidInput("ink site link exceeds split"));
            }
            if input.device_depth && s.reference != 0 {
                if input.frame.key {
                    return Err(WgpuError::InvalidInput(
                        "keyframe site must not carry non-zero anchor reference",
                    ));
                }
                if s.reference > anchor_count {
                    return Err(WgpuError::InvalidInput(
                        "site reference exceeds latched anchor count",
                    ));
                }
            }
        }

        for p in &input.patches[..patch_count as usize] {
            if p.to >= count || p.from >= count {
                return Err(WgpuError::InvalidInput("patch index out of bounds"));
            }
        }

        Ok(())
    }

    /// Reconstruct a prepared `WSP6` frame on the GPU and return the zero-copy GPU-resident
    /// output storage buffer containing `frame.count` packed 16-byte `Point` records
    /// (`array<vec4<u32>>`).
    ///
    /// On WebGPU (`wasm32`), consume the returned GPU-resident buffer directly in render
    /// pipelines (or map a staging copy asynchronously via `wgpu::BufferSlice::map_async`).
    pub fn reconstruct(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<&wgpu::Buffer, WgpuError> {
        Self::validate_frame_input(input, self.anchor_count)?;

        let count = input.frame.count;
        let split = input.frame.split;
        let patch_count = input.frame.patches;

        self.last_count = count;
        if count == 0 {
            if input.frame.key {
                self.anchor_count = 0;
            }
            return Ok(&self.buffers.output);
        }

        self.ensure_capacity(device, count as usize, patch_count as usize, input.frame.key);

        let active_sites = &input.sites[..count as usize];
        queue.write_buffer(&self.buffers.sites, 0, sites_as_bytes(active_sites));
        if patch_count > 0 {
            let active_patches = &input.patches[..patch_count as usize];
            queue.write_buffer(&self.buffers.patches, 0, patches_as_bytes(active_patches));
        }

        self.param_staging.clear();
        let num_tiles = count.div_ceil(WG_SIZE);

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-reconstruct"),
        });

        // Stage 1: device-side slope & depth prefix scans (base 0..split, then ink split..count).
        if input.device_depth {
            {
                let mut params = ParamWriter {
                    staging: &mut self.param_staging,
                    stride: self.param_stride,
                };
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("subwsp-stage1-scan"),
                    timestamp_writes: None,
                });
                if split > 0 {
                    Self::encode_site_scan(
                        &mut pass,
                        &self.pipelines,
                        &self.buffers,
                        &mut params,
                        0,
                        split,
                        0, // slope
                    );
                    Self::encode_site_scan(
                        &mut pass,
                        &self.pipelines,
                        &self.buffers,
                        &mut params,
                        0,
                        split,
                        1, // depth
                    );
                }
                let ink_len = count - split;
                if ink_len > 0 {
                    Self::encode_site_scan(
                        &mut pass,
                        &self.pipelines,
                        &self.buffers,
                        &mut params,
                        split,
                        ink_len,
                        0, // slope
                    );
                    Self::encode_site_scan(
                        &mut pass,
                        &self.pipelines,
                        &self.buffers,
                        &mut params,
                        split,
                        ink_len,
                        1, // depth
                    );
                }
            }
            if input.frame.key {
                encoder.copy_buffer_to_buffer(
                    &self.buffers.surfaces,
                    0,
                    &self.buffers.anchor_surfaces,
                    0,
                    u64::from(count) * 4,
                );
            }
        }

        // Stage 2: init (key, idx) pairs + 3-pass 19-bit stable LSD radix sort (7 + 7 + 5 bits).
        let init_off = self.push_param(&RadixParams {
            n: count,
            shift: 0,
            mask: 0,
            num_tiles,
            device_depth: u32::from(input.device_depth),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let pass0_off = self.push_param(&RadixParams {
            n: count,
            shift: 0,
            mask: 127,
            num_tiles,
            device_depth: u32::from(input.device_depth),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let pass1_off = self.push_param(&RadixParams {
            n: count,
            shift: 7,
            mask: 127,
            num_tiles,
            device_depth: u32::from(input.device_depth),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let pass2_off = self.push_param(&RadixParams {
            n: count,
            shift: 14,
            mask: 31,
            num_tiles,
            device_depth: u32::from(input.device_depth),
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let pack_off = self.push_param(&PackParams {
            n: count,
            patch_count,
            _pad0: 0,
            _pad1: 0,
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-stage2-radix"),
                timestamp_writes: None,
            });
            // Write initial (key, i) into pairs_a (bg_radix_b_to_a has pairs_out = pairs_a).
            pass.set_pipeline(&self.pipelines.init_keys);
            pass.set_bind_group(0, &self.buffers.bg_radix_b_to_a, &[init_off]);
            pass.dispatch_workgroups(num_tiles, 1, 1);

            let radix_passes = [
                (pass0_off, 128u32, true),  // pairs_a -> pairs_b
                (pass1_off, 128u32, false), // pairs_b -> pairs_a
                (pass2_off, 32u32, true),   // pairs_a -> pairs_b
            ];
            for (r_off, bins, a_to_b) in radix_passes {
                let bg = if a_to_b {
                    &self.buffers.bg_radix_a_to_b
                } else {
                    &self.buffers.bg_radix_b_to_a
                };
                pass.set_pipeline(&self.pipelines.radix_histogram);
                pass.set_bind_group(0, bg, &[r_off]);
                pass.dispatch_workgroups(num_tiles, 1, 1);

                let mut params = ParamWriter {
                    staging: &mut self.param_staging,
                    stride: self.param_stride,
                };
                Self::encode_array_scan(
                    &mut pass,
                    &self.pipelines,
                    &self.buffers,
                    &self.buffers.bg_array_tile_hists,
                    &mut params,
                    bins * num_tiles,
                    2, // exclusive u32 sum
                );

                pass.set_pipeline(&self.pipelines.radix_scatter);
                pass.set_bind_group(0, bg, &[r_off]);
                pass.dispatch_workgroups(num_tiles, 1, 1);
            }
        }

        if !input.device_depth && input.frame.key {
            encoder.copy_buffer_to_buffer(
                &self.buffers.surfaces,
                0,
                &self.buffers.anchor_surfaces,
                0,
                u64::from(count) * 4,
            );
        }

        // Stage 3: deterministic last-wins ComputePatch replay + pack into vec4<u32>.
        if patch_count > 0 {
            encoder.clear_buffer(&self.buffers.patch_win, 0, Some(u64::from(count) * 4));
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("subwsp-stage3-pack"),
                timestamp_writes: None,
            });
            if patch_count > 0 {
                let patch_wgs = patch_count.div_ceil(WG_SIZE);
                pass.set_pipeline(&self.pipelines.patch_mark);
                pass.set_bind_group(0, &self.buffers.bg_pack, &[pack_off]);
                pass.dispatch_workgroups(patch_wgs, 1, 1);

                pass.set_pipeline(&self.pipelines.patch_apply);
                pass.set_bind_group(0, &self.buffers.bg_pack, &[pack_off]);
                pass.dispatch_workgroups(patch_wgs, 1, 1);
            }
            pass.set_pipeline(&self.pipelines.pack_points);
            pass.set_bind_group(0, &self.buffers.bg_pack, &[pack_off]);
            pass.dispatch_workgroups(num_tiles, 1, 1);
        }

        queue.write_buffer(&self.param_buf, 0, &self.param_staging);
        queue.submit(Some(encoder.finish()));

        if input.frame.key {
            self.anchor_count = count;
        }
        Ok(&self.buffers.output)
    }

    /// Reconstruct a prepared `WSP6` frame on the GPU and read back the exact
    /// `frame.count * 16` little-endian `Point` bytes into host memory.
    ///
    /// Native-only (`#[cfg(not(target_arch = "wasm32"))]`) because synchronous
    /// `device.poll(Maintain::Wait)` + blocking channel readback is unsupported on
    /// browser WebGPU; WebGPU callers should consume [`Self::reconstruct`] GPU-resident.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn reconstruct_to_vec(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        input: &ComputeFrameRef<'_>,
    ) -> Result<Vec<u8>, WgpuError> {
        let _ = self.reconstruct(device, queue, input)?;
        let count = input.frame.count as usize;
        if count == 0 {
            return Ok(Vec::new());
        }
        let byte_len = (count * 16) as u64;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("subwsp-readback-copy"),
        });
        encoder.copy_buffer_to_buffer(&self.buffers.output, 0, &self.buffers.readback, 0, byte_len);
        queue.submit(Some(encoder.finish()));

        let slice = self.buffers.readback.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        match rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(_)) => return Err(WgpuError::ReadbackFailed("buffer map_async failed")),
            Err(_) => return Err(WgpuError::ReadbackFailed("buffer map callback dropped")),
        }

        let data = slice.get_mapped_range();
        let out = data.to_vec();
        drop(data);
        self.buffers.readback.unmap();
        Ok(out)
    }

    /// GPU-resident packed output buffer (`array<vec4<u32>>`, 16 bytes per splat).
    #[inline]
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.buffers.output
    }

    /// Number of valid splat records written by the most recent [`Self::reconstruct`] call.
    #[inline]
    pub fn last_count(&self) -> u32 {
        self.last_count
    }

    /// GPU-resident reconstructed `surfaces` buffer from the most recent frame.
    #[inline]
    pub fn surfaces_buffer(&self) -> &wgpu::Buffer {
        &self.buffers.surfaces
    }

    /// GPU-resident anchor `surfaces` buffer latched from the most recent keyframe.
    #[inline]
    pub fn anchor_surfaces_buffer(&self) -> &wgpu::Buffer {
        &self.buffers.anchor_surfaces
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_site() -> ComputeSite {
        ComputeSite {
            xy: 8 | (8 << 16),
            shape: (16 << 8) | (10 << 16) | (4 << 24),
            pigment: 0,
            surface: 1000 | (128 << 16) | (128 << 24),
            link: 255 << 24,
            reference: 0,
        }
    }

    #[test]
    fn rejects_out_of_bounds_patches_links_references_and_groups() {
        let base_frame = ComputeFrame {
            count: 2,
            split: 1,
            patches: 0,
            key: true,
        };

        // Valid baseline passes.
        let mut sites = [valid_site(), valid_site()];
        sites[1].link = (255 << 24) | 1; // ink site linking to base site 1 (1-based <= split=1)
        assert!(WgpuReconstructor::validate_frame_input(
            &ComputeFrameRef {
                sites: &sites,
                patches: &[],
                frame: base_frame,
                device_depth: true,
            },
            0,
        )
        .is_ok());

        // 1. Out-of-bounds patch.from -> Err
        assert!(WgpuReconstructor::validate_frame_input(
            &ComputeFrameRef {
                sites: &sites,
                patches: &[ComputePatch { to: 0, from: 2 }],
                frame: ComputeFrame {
                    patches: 1,
                    ..base_frame
                },
                device_depth: true,
            },
            0,
        )
        .is_err());

        // 2. Out-of-bounds patch.to -> Err
        assert!(WgpuReconstructor::validate_frame_input(
            &ComputeFrameRef {
                sites: &sites,
                patches: &[ComputePatch { to: 2, from: 0 }],
                frame: ComputeFrame {
                    patches: 1,
                    ..base_frame
                },
                device_depth: true,
            },
            0,
        )
        .is_err());

        // 3. Patch count > MAX_RECORDS -> Err
        assert!(WgpuReconstructor::validate_frame_input(
            &ComputeFrameRef {
                sites: &sites,
                patches: &[],
                frame: ComputeFrame {
                    patches: MAX_RECORDS + 1,
                    ..base_frame
                },
                device_depth: false,
            },
            0,
        )
        .is_err());

        // 4. Non-zero link on base site (i < split) -> Err
        let mut bad_base_link = sites;
        bad_base_link[0].link = (255 << 24) | 1;
        assert!(WgpuReconstructor::validate_frame_input(
            &ComputeFrameRef {
                sites: &bad_base_link,
                patches: &[],
                frame: base_frame,
                device_depth: true,
            },
            0,
        )
        .is_err());

        // 5. Ink site link > split -> Err
        let mut bad_ink_link = sites;
        bad_ink_link[1].link = (255 << 24) | 2;
        assert!(WgpuReconstructor::validate_frame_input(
            &ComputeFrameRef {
                sites: &bad_ink_link,
                patches: &[],
                frame: base_frame,
                device_depth: true,
            },
            0,
        )
        .is_err());

        // 6. Non-zero reference on keyframe (device_depth = true) -> Err
        let mut bad_key_ref = sites;
        bad_key_ref[0].reference = 1;
        assert!(WgpuReconstructor::validate_frame_input(
            &ComputeFrameRef {
                sites: &bad_key_ref,
                patches: &[],
                frame: base_frame,
                device_depth: true,
            },
            4,
        )
        .is_err());

        // 7. Delta site reference > anchor_count (device_depth = true) -> Err
        let mut bad_delta_ref = sites;
        bad_delta_ref[0].reference = 5;
        assert!(WgpuReconstructor::validate_frame_input(
            &ComputeFrameRef {
                sites: &bad_delta_ref,
                patches: &[],
                frame: ComputeFrame {
                    key: false,
                    ..base_frame
                },
                device_depth: true,
            },
            4,
        )
        .is_err());

        // 8. Depth group >= 8 -> Err
        let mut bad_group = sites;
        bad_group[0].shape = 8 | (16 << 8);
        assert!(WgpuReconstructor::validate_frame_input(
            &ComputeFrameRef {
                sites: &bad_group,
                patches: &[],
                frame: base_frame,
                device_depth: false,
            },
            0,
        )
        .is_err());
    }
}
