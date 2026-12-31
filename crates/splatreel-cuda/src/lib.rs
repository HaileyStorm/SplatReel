//! CUDA ordered transforms for lossless SplatReel streams. Construct one
//! [CudaCodec] per stream of requests to amortize NVRTC and buffer setup.
//! Calls are synchronous. Zstd and framing remain on the host. Device
//! playback verifies reconstructed records using one CRC per tile.
mod duplex;
pub use cudarc::driver::{CudaStream, CudaView};
pub use duplex::Pairing;

use cudarc::{
    driver::{
        self, sys::CUevent_flags, CudaContext, CudaEvent, CudaFunction, CudaSlice, LaunchConfig,
        PushKernelArg,
    },
    nvrtc::{self, compile_ptx_with_opts, CompileOptions},
};
use std::{ops::Range, sync::Arc};
use sub_windsplat_core::{
    reel::{
        device::{crc_tables, Batch, Writer},
        Decoder,
    },
    Drawing, Error, Options, Result,
};

/// Stream event times for completed dispatches. Includes neither cold setup
/// nor CPU prediction, entropy coding, checksums or callback time.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub batches: usize,
    pub transformed: usize,
    pub fallback: usize,
    pub upload_ms: f64,
    pub kernels_ms: f64,
    pub download_ms: f64,
}

fn error(e: impl std::fmt::Display) -> Error {
    Error::Message(format!("CUDA: {e}"))
}

// Use cacheable pinned host memory in both directions. Write-combined
// memory is unsuitable here because the CPU also reads the slabs for
// checksums, entropy coding and renderer callbacks.
struct Host {
    ctx: Arc<CudaContext>,
    ptr: std::ptr::NonNull<u8>,
    capacity: usize,
}

impl Host {
    fn staging<'a>(
        slot: &'a mut Option<Self>,
        ctx: &Arc<CudaContext>,
        bytes: usize,
    ) -> Result<&'a mut [u8]> {
        if slot.as_ref().is_none_or(|h| h.capacity < bytes) {
            *slot = None;
            ctx.bind_to_thread().map_err(error)?;
            // SAFETY: allocate a bounded, nonempty batch and initialize
            // every byte before producing a Rust reference.
            let ptr = unsafe { driver::result::malloc_host(bytes, 0).map_err(error)? };
            let ptr = std::ptr::NonNull::new(ptr.cast::<u8>())
                .ok_or(Error::Invalid("CUDA host memory"))?;
            unsafe { ptr.as_ptr().write_bytes(0, bytes) };
            *slot = Some(Self {
                ctx: Arc::clone(ctx),
                ptr,
                capacity: bytes,
            });
        }
        // SAFETY: unique access to the allocation, synchronized at the
        // end of each dispatch before it can be reused.
        Ok(unsafe { std::slice::from_raw_parts_mut(slot.as_ref().unwrap().ptr.as_ptr(), bytes) })
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: this object owns the one allocation returned by malloc_host.
        if self.ctx.bind_to_thread().is_ok() {
            self.ctx
                .record_err(unsafe { driver::result::free_host(self.ptr.as_ptr().cast()) });
        }
    }
}

struct Buffers {
    jobs: CudaSlice<u32>,
    src: CudaSlice<u8>,
    dst: CudaSlice<u8>,
    totals: CudaSlice<u32>,
}

#[derive(Default)]
struct Slot {
    input: Option<Host>,
    output: Option<Host>,
}

pub struct CudaCodec {
    stream: Arc<CudaStream>,
    name: String,
    encode: CudaFunction,
    decode: CudaFunction,
    carry: CudaFunction,
    finish: CudaFunction,
    checksums: CudaFunction,
    tables: Option<CudaSlice<u32>>,
    tile_crc: Option<Host>,
    events: [CudaEvent; 4],
    buffers: Option<Buffers>,
    slots: [Slot; 2],
    overlap: bool,
    stats: Stats,
}

impl CudaCodec {
    /// Open the given device and compile the kernels for its compute capability.
    /// Both the CUDA driver and toolkit's NVRTC must be on the library path.
    pub fn new(ordinal: usize) -> Result<Self> {
        // SAFETY: probe the same driver/toolkit shared libraries that cudarc
        // dynamically loads below. No borrowed symbols escape these probes.
        if !unsafe { driver::sys::is_culib_present() && nvrtc::sys::is_culib_present() } {
            return Err(Error::Invalid("CUDA driver or NVRTC library unavailable"));
        }
        let ctx = CudaContext::new(ordinal).map_err(error)?;
        let (major, minor) = ctx.compute_capability().map_err(error)?;
        let name = format!("{} sm_{major}{minor}", ctx.name().map_err(error)?);
        let opts = CompileOptions {
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        };
        let module = ctx
            .load_module(compile_ptx_with_opts(include_str!("ordered.cu"), opts).map_err(error)?)
            .map_err(error)?;
        let event = || {
            ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(error)
        };
        Ok(Self {
            stream: ctx.new_stream().map_err(error)?,
            name,
            encode: module.load_function("encode").map_err(error)?,
            decode: module.load_function("decode").map_err(error)?,
            carry: module.load_function("carry").map_err(error)?,
            finish: module.load_function("finish").map_err(error)?,
            checksums: module.load_function("checksums").map_err(error)?,
            tables: None,
            tile_crc: None,
            events: [event()?, event()?, event()?, event()?],
            buffers: None,
            slots: Default::default(),
            overlap: true,
            stats: Stats::default(),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.name
    }

    /// Overlap host stages and device transfers for successive batches.
    /// Enabled by default. Disabling frees the second pinned pair (up to
    /// 128 MiB) and uses one staging slot on memory-constrained hosts.
    pub fn set_overlap(&mut self, enabled: bool) {
        self.overlap = enabled;
        if !enabled {
            self.slots[1] = Slot::default();
        }
    }

    /// Take cumulative measurements and reset the counters.
    pub fn take_stats(&mut self) -> Stats {
        std::mem::take(&mut self.stats)
    }

    /// Encode with the ordered GPU profile. Forced cuts and timing are retained.
    pub fn encode(&mut self, o: &Options, drawings: &[Drawing]) -> Result<Vec<u8>> {
        let mut writer = Writer::new(o, drawings.len())?;
        self.run(
            0..drawings.len(),
            |first, slot, ctx| {
                Batch::encode_in(o, drawings, first, |n| Host::staging(slot, ctx, n))
            },
            |batch, output| writer.append(batch, output),
        )?;
        writer.finish()
    }

    /// Decode a range in timeline order, validating the entire batch before
    /// delivering it. Non-ordered packets retain the normal CPU decoder.
    pub fn visit(
        &mut self,
        reader: &mut Decoder<'_>,
        range: Range<usize>,
        mut visit: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        if range.start > range.end || range.end > reader.index().len() {
            return Err(Error::Invalid("Invalid CUDA range"));
        }
        // Do not stage a purely adaptive range just to copy it back.
        if !reader.has_ordered(range.clone())? {
            self.stats.fallback += range.len();
            for i in range {
                visit(i, reader.decode(i)?)?;
            }
            return Ok(());
        }
        let end = range.end;
        self.run(
            range,
            |first, slot, ctx| {
                Batch::decode_in(reader, first..end, |n| Host::staging(slot, ctx, n))
            },
            |batch, output| batch.visit(output, &mut visit),
        )
    }

    /// Pass checked record buffers directly to a CUDA consumer. Submit
    /// downstream work on the supplied stream before returning so the next
    /// batch cannot overwrite a drawing in use. Only per-tile CRCs return
    /// to the host. Non-ordered packets are decoded on CPU and uploaded.
    pub fn visit_device(
        &mut self,
        reader: &mut Decoder<'_>,
        mut range: Range<usize>,
        mut visit: impl FnMut(usize, &Arc<CudaStream>, CudaView<'_, u8>) -> Result<()>,
    ) -> Result<()> {
        if range.start > range.end || range.end > reader.index().len() {
            return Err(Error::Invalid("Invalid CUDA range"));
        }
        if range.is_empty() {
            return Ok(());
        }
        let ctx = Arc::clone(self.stream.context());
        fn prepare<'a>(
            reader: &mut Decoder<'_>,
            range: Range<usize>,
            slot: &'a mut Option<Host>,
            ctx: &Arc<CudaContext>,
        ) -> Result<Batch<&'a mut [u8]>> {
            Batch::decode_in(reader, range, |n| Host::staging(slot, ctx, n))
        }
        let mut slots = std::mem::take(&mut self.slots);
        let [a, b] = &mut slots;
        let end = range.end;
        let mut first = prepare(reader, range.clone(), &mut a.input, &ctx)?;
        loop {
            // Fill the other pinned slab during upload and reconstruction.
            // A renderer must get the verified records before the next upload
            // reuses device storage. Its commands run on this same stream.
            let more = self.overlap && first.end() < end;
            let (_, next) = self.transform(&first, None, || {
                more.then(|| prepare(reader, first.end()..end, &mut b.input, &ctx))
                    .transpose()
            })?;
            self.deliver(range.start, &first, &mut visit)?;
            range.start = first.end();
            drop(first);
            if range.start == end {
                break;
            }
            if let Some(second) = next {
                let more = second.end() < end;
                let (_, third) = self.transform(&second, None, || {
                    more.then(|| prepare(reader, second.end()..end, &mut a.input, &ctx))
                        .transpose()
                })?;
                self.deliver(range.start, &second, &mut visit)?;
                range.start = second.end();
                let Some(next) = third else { break };
                first = next;
            } else {
                first = prepare(reader, range.clone(), &mut a.input, &ctx)?;
            }
        }
        self.slots = slots;
        Ok(())
    }

    fn deliver(
        &self,
        first: usize,
        batch: &Batch<&mut [u8]>,
        visit: &mut impl FnMut(usize, &Arc<CudaStream>, CudaView<'_, u8>) -> Result<()>,
    ) -> Result<()> {
        let result = &self.buffers.as_ref().unwrap().src;
        let skip = batch.jobs().len() - (batch.end() - first);
        for (i, job) in batch.jobs()[skip..].iter().enumerate() {
            let start = job[0] as usize;
            let end = start + (job[1] * job[6]) as usize;
            visit(first + i, &self.stream, result.slice(start..end))?;
        }
        Ok(())
    }

    // Each pair shares one stream and one set of device slabs. While the
    // first transfer/transform runs, prepare the next input. While the second
    // runs, entropy-code or deliver the first result. Small clips allocate
    // only the first slot. The callback never sees in-flight memory.
    fn run(
        &mut self,
        mut range: Range<usize>,
        mut prepare: impl for<'a> FnMut(
            usize,
            &'a mut Option<Host>,
            &Arc<CudaContext>,
        ) -> Result<Batch<&'a mut [u8]>>,
        mut consume: impl FnMut(&Batch<&mut [u8]>, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let ctx = Arc::clone(self.stream.context());
        let mut slots = std::mem::take(&mut self.slots);
        let [a, b] = &mut slots;
        while !range.is_empty() {
            let first = prepare(range.start, &mut a.input, &ctx)?;
            let more = self.overlap && first.end() < range.end;
            let (out, next) = self.transform(&first, Some(&mut a.output), || {
                more.then(|| prepare(first.end(), &mut b.input, &ctx))
                    .transpose()
            })?;
            if let Some(second) = next {
                let (other, ()) =
                    self.transform(&second, Some(&mut b.output), || consume(&first, out))?;
                consume(&second, other)?;
                range.start = second.end();
            } else {
                consume(&first, out)?;
                range.start = first.end();
            }
        }
        self.slots = slots;
        Ok(())
    }

    fn transform<'a, T>(
        &mut self,
        batch: &'a Batch<&mut [u8]>,
        slot: Option<&'a mut Option<Host>>,
        during: impl FnOnce() -> Result<T>,
    ) -> Result<(&'a [u8], T)> {
        let resident = slot.is_none();
        if !resident && batch.jobs().iter().all(|job| job[7] != 0) {
            self.stats.fallback += batch.jobs().len();
            return Ok((batch.input(), during()?));
        }
        let jobs = batch.jobs();
        let count = jobs.len() as u32;
        let mut meta = Vec::with_capacity(11 * jobs.len());
        let mut tiles = 0u32;
        for job in jobs {
            let key_tile = if job[3] == 0 {
                0
            } else {
                let key = jobs
                    .binary_search_by_key(&job[2], |j| j[0])
                    .map_err(|_| Error::Invalid("CUDA key offset"))?;
                meta[11 * key + 8]
            };
            let n = job[1].div_ceil(256);
            meta.extend_from_slice(job);
            meta.extend_from_slice(&[tiles, n, key_tile]);
            tiles += n;
        }
        for i in 0..jobs.len() {
            meta.extend(std::iter::repeat_n(i as u32, meta[11 * i + 9] as usize));
        }
        let bytes = batch.input().len();
        let s = &self.stream;
        let sums = tiles as usize * (jobs[0][6] / 4) as usize;
        if self.buffers.as_ref().is_none_or(|b| {
            b.src.len() < bytes || b.jobs.len() < meta.len() || b.totals.len() < sums
        }) {
            let old = self.buffers.take();
            let capacity = old.as_ref().map_or(bytes, |b| b.src.len().max(bytes));
            let descriptors = old
                .as_ref()
                .map_or(meta.len(), |b| b.jobs.len().max(meta.len()));
            let total_capacity = old.as_ref().map_or(sums, |b| b.totals.len().max(sums));
            drop(old);
            self.buffers = Some(Buffers {
                src: s.alloc_zeros(capacity).map_err(error)?,
                dst: s.alloc_zeros(capacity).map_err(error)?,
                jobs: s.alloc_zeros(descriptors).map_err(error)?,
                totals: s.alloc_zeros(total_capacity).map_err(error)?,
            });
        }
        let b = self.buffers.as_mut().unwrap();
        let output = if let Some(slot) = slot {
            Host::staging(slot, s.context(), bytes)?
        } else {
            debug_assert!(batch.inverse());
            if self.tables.is_none() {
                self.tables = Some(s.clone_htod(&crc_tables()).map_err(error)?);
            }
            &mut []
        };
        // A failed launch or event must not release host buffers while a
        // preceding asynchronous transfer could still reference them.
        struct Pending<'a>(&'a CudaStream);
        impl Drop for Pending<'_> {
            fn drop(&mut self) {
                let _ = self.0.synchronize();
            }
        }
        let pending = Pending(s);
        let [start, uploaded, computed, downloaded] = &self.events;
        start.record(s).map_err(error)?;
        s.memcpy_htod(&meta, &mut b.jobs).map_err(error)?;
        s.memcpy_htod(batch.input(), &mut b.src).map_err(error)?;
        uploaded.record(s).map_err(error)?;
        let config = |blocks| LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: Batch owns validated, contiguous inputs. Every job has the
        // same 16/32-byte stride; all offsets and keys are within this slab.
        // The 11-u32 ABI and owners table above match ordered.cu. Each tile
        // writes disjoint records and W totals. Kernel boundaries on this
        // stream order the prefix, carry and key reads before reuse.
        unsafe {
            if batch.inverse() {
                s.launch_builder(&self.decode)
                    .arg(&b.jobs)
                    .arg(&count)
                    .arg(&b.src)
                    .arg(&mut b.dst)
                    .arg(&mut b.totals)
                    .launch(config(tiles))
                    .map_err(error)?;
                s.launch_builder(&self.carry)
                    .arg(&b.jobs)
                    .arg(&mut b.totals)
                    .launch(config(count))
                    .map_err(error)?;
                s.launch_builder(&self.finish)
                    .arg(&b.jobs)
                    .arg(&count)
                    .arg(&b.dst)
                    .arg(&mut b.src)
                    .arg(&b.totals)
                    .launch(config(tiles))
                    .map_err(error)?;
                if resident {
                    // The final pass no longer needs tile carries. Reuse one
                    // word per tile there for the reconstructed CRC.
                    s.launch_builder(&self.checksums)
                        .arg(&b.jobs)
                        .arg(&count)
                        .arg(&b.src)
                        .arg(self.tables.as_ref().unwrap())
                        .arg(&mut b.totals)
                        .launch(config(tiles))
                        .map_err(error)?;
                }
            } else {
                s.launch_builder(&self.encode)
                    .arg(&b.jobs)
                    .arg(&count)
                    .arg(&b.src)
                    .arg(&mut b.dst)
                    .launch(config(tiles))
                    .map_err(error)?;
            }
        }
        computed.record(s).map_err(error)?;
        let result = if batch.inverse() { &b.src } else { &b.dst };
        let crc = if resident {
            // Pageable downloads can block the host before it can prepare
            // the next batch. Reuse a small pinned checksum allocation.
            let bytes = Host::staging(&mut self.tile_crc, s.context(), tiles as usize * 4)?;
            // SAFETY: the allocation is initialized and uniquely borrowed.
            // Every u32 bit pattern is valid. Check alignment before use.
            let (before, words, after) = unsafe { bytes.align_to_mut::<u32>() };
            if !before.is_empty() || !after.is_empty() {
                return Err(Error::Invalid("Unaligned CUDA checksum buffer"));
            }
            s.memcpy_dtoh(&b.totals.slice(..tiles as usize), words)
                .map_err(error)?;
            Some(words)
        } else {
            s.memcpy_dtoh(&result.slice(..bytes), output)
                .map_err(error)?;
            None
        };
        downloaded.record(s).map_err(error)?;
        let work = during()?;
        downloaded.synchronize().map_err(error)?;
        std::mem::forget(pending);
        if let Some(sums) = crc {
            batch.verify_tiles(sums, 256)?;
        }
        self.stats.batches += 1;
        let fallback = jobs.iter().filter(|job| job[7] != 0).count();
        self.stats.fallback += fallback;
        self.stats.transformed += jobs.len() - fallback;
        self.stats.upload_ms += f64::from(start.elapsed_ms(uploaded).map_err(error)?);
        self.stats.kernels_ms += f64::from(uploaded.elapsed_ms(computed).map_err(error)?);
        self.stats.download_ms += f64::from(computed.elapsed_ms(downloaded).map_err(error)?);
        Ok((output, work))
    }
}
