//! Full checked passes, plus CUDA event intervals on the same stream.
use super::{from_wsp, reel, verify, wsp, Result};
use splatreel_cuda::{CudaCodec, Stats};
use std::{hint::black_box, time::Instant};

fn report(label: &str, raw: usize, times: &mut [(f64, Stats)]) {
    times.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (ms, s) = times[times.len() / 2];
    println!("{label} total_ms={ms:.6} MBps={:.3} upload_ms={:.6} kernels_ms={:.6} download_ms={:.6} batches={} ordered={} cpu_fallback={}",
        raw as f64/(ms*1000.),s.upload_ms,s.kernels_ms,s.download_ms,s.batches,s.transformed,s.fallback);
}

pub(super) fn bench(gpu: &mut CudaCodec, source: &[u8], passes: usize) -> Result<()> {
    let (o, drawings) = from_wsp(source)?;
    let raw: usize = drawings.iter().map(|d| d.records.len()).sum();
    let n = drawings.len();
    let mut enc = Vec::new();
    let mut dec = Vec::new();
    let mut resident = Vec::new();
    let mut cpu = Vec::new();
    let mut cpu_encode = Vec::new();
    let mut cpu_parallel = Vec::new();
    // Exclude initial allocation and lazy kernel loading from the warm passes.
    let warm = Instant::now();
    let sample = gpu.encode(&o, &drawings)?;
    let first_encode = warm.elapsed();
    let mut reader = reel::Decoder::new(&sample)?;
    gpu.visit(&mut reader, 0..n, |i, r| {
        if r != drawings[i].records {
            return Err(wsp::Error::Invalid("CUDA record mismatch"));
        }
        Ok(())
    })?;
    let first_decode = warm.elapsed() - first_encode;
    // Check the actual spans exposed to a device renderer once, outside
    // timing. Timed resident passes return only the tile checksums.
    gpu.visit_device(&mut reader, 0..n, |i, stream, view| {
        let bytes = stream
            .clone_dtoh(&view)
            .map_err(|e| wsp::Error::Message(e.to_string()))?;
        stream
            .synchronize()
            .map_err(|e| wsp::Error::Message(e.to_string()))?;
        if bytes != drawings[i].records {
            return Err(wsp::Error::Invalid("CUDA resident record mismatch"));
        }
        Ok(())
    })?;
    verify(&sample, Some(source), None)?;
    // Hold the filter choices fixed. This isolates the cost of moving the
    // actual transform, as distinct from changing the compression profile.
    let compare = || -> wsp::Result<()> {
        if reel::encode_ordered_parallel(&o, &drawings)? != sample {
            return Err(wsp::Error::Invalid("CUDA/CPU ordered output mismatch"));
        }
        Ok(())
    };
    compare()?;
    let prefetch = || -> wsp::Result<()> {
        reel::Decoder::new(&sample)?.visit_parallel(0..n, |_, bytes| {
            black_box(bytes);
            Ok(())
        })
    };
    prefetch()?;
    // Seek into a dependency group without an already resident key.
    let i = reader
        .index()
        .iter()
        .enumerate()
        .rfind(|(i, e)| *i != e.key as usize)
        .map_or(n - 1, |(i, _)| i);
    let t = drawings[i].timing;
    let mut seek = reel::Decoder::new(&sample)?;
    assert_eq!(seek.find(t.frame + t.hold - 1)?, i);
    gpu.visit(&mut seek, i..i + 1, |_, bytes| {
        if bytes != drawings[i].records {
            return Err(wsp::Error::Invalid("CUDA seek mismatch"));
        }
        Ok(())
    })?;
    println!("ordered_profile drawings={n} raw={raw} reel={} passes={passes} threads={} first_encode_ms={:.3} first_decode_ms={:.3}",sample.len(),rayon::current_num_threads(),first_encode.as_secs_f64()*1000.,first_decode.as_secs_f64()*1000.);
    gpu.take_stats();
    for _ in 0..passes {
        let start = Instant::now();
        let file = gpu.encode(&o, &drawings)?;
        enc.push((start.elapsed().as_secs_f64() * 1000., gpu.take_stats()));
        if file != sample {
            return Err("Unstable CUDA encoding".into());
        }
        let start = Instant::now();
        let mut d = reel::Decoder::new(&file)?;
        gpu.visit(&mut d, 0..n, |_, bytes| {
            black_box(bytes);
            Ok(())
        })?;
        dec.push((start.elapsed().as_secs_f64() * 1000., gpu.take_stats()));
        let start = Instant::now();
        let mut d = reel::Decoder::new(&file)?;
        gpu.visit_device(&mut d, 0..n, |_, _, view| {
            black_box(view);
            Ok(())
        })?;
        resident.push((start.elapsed().as_secs_f64() * 1000., gpu.take_stats()));
        let start = Instant::now();
        let mut d = reel::Decoder::new(&file)?;
        for i in 0..n {
            black_box(d.decode(i)?);
        }
        cpu.push(start.elapsed());
        let start = Instant::now();
        prefetch()?;
        cpu_parallel.push(start.elapsed());
        let start = Instant::now();
        let control = reel::encode_ordered_parallel(&o, &drawings)?;
        cpu_encode.push(start.elapsed());
        black_box(control);
    }
    report("cuda_encode", raw, &mut enc);
    report("cuda_decode", raw, &mut dec);
    report("cuda_resident", raw, &mut resident);
    if enc[0].1.batches > 1 || dec[0].1.batches > 1 {
        // Same packet choices and transfers with host overlap disabled.
        gpu.set_overlap(false);
        let (mut forward, mut inverse, mut device) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..passes {
            let start = Instant::now();
            let file = gpu.encode(&o, &drawings)?;
            forward.push((start.elapsed().as_secs_f64() * 1000., gpu.take_stats()));
            if file != sample {
                return Err("GPU overlap changed the stream".into());
            }
            let start = Instant::now();
            let mut d = reel::Decoder::new(&file)?;
            gpu.visit(&mut d, 0..n, |_, bytes| {
                black_box(bytes);
                Ok(())
            })?;
            inverse.push((start.elapsed().as_secs_f64() * 1000., gpu.take_stats()));
            let start = Instant::now();
            let mut d = reel::Decoder::new(&file)?;
            gpu.visit_device(&mut d, 0..n, |_, _, view| {
                black_box(view);
                Ok(())
            })?;
            device.push((start.elapsed().as_secs_f64() * 1000., gpu.take_stats()));
        }
        report("single_encode", raw, &mut forward);
        report("single_decode", raw, &mut inverse);
        report("single_resident", raw, &mut device);
        gpu.set_overlap(true);
    }
    println!(
        "cpu_ordered serial_decode_ms={:.6} parallel_decode_ms={:.6} parallel_encode_ms={:.6}",
        super::median(cpu),
        super::median(cpu_parallel),
        super::median(cpu_encode)
    );
    Ok(())
}

pub(super) fn open() -> Result<CudaCodec> {
    let start = Instant::now();
    let gpu = CudaCodec::new(0)?;
    eprintln!(
        "CUDA {} setup_ms={:.3}",
        gpu.device_name(),
        start.elapsed().as_secs_f64() * 1000.
    );
    Ok(gpu)
}

pub(super) fn duplex(cmd: &str, args: &[String], threads: Option<usize>) -> Result<()> {
    use super::{fs, save, unpack, Path, USAGE};
    use splatreel_cuda::Pairing;
    let (requested, args) = match args {
        [flag, number, rest @ ..] if flag == "--cpu-workers" => {
            (Some(number.parse::<usize>()?), rest)
        }
        _ => (None, args),
    };
    let mode = match args.first().map(String::as_str) {
        Some("cpu-encode") => Pairing::CpuEncode,
        Some("cuda-encode") => Pairing::CudaEncode,
        _ => return Err(USAGE.into()),
    };
    let (src, play, output, passes) = match (cmd, &args[1..]) {
        ("duplex", [src, file, play, dir]) => {
            if Path::new(file).try_exists()? || file == dir {
                return Err("Use fresh, distinct output paths".into());
            }
            (src, play, Some((file, dir)), 0)
        }
        ("duplex-bench", [src, play] | [src, play, _]) => {
            let n = args
                .get(3)
                .map(|s| s.parse::<std::num::NonZeroUsize>())
                .transpose()?
                .map_or(5, |n| n.get());
            (src, play, None, n)
        }
        _ => return Err(USAGE.into()),
    };
    let total = threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map_or(2, usize::from)
            .max(2)
    });
    if total < 2 || requested.is_some_and(|k| k == 0 || k >= total) {
        return Err("Duplex needs at least one worker for each stream".into());
    }
    let source = fs::read(src)?;
    let (o, drawings) = from_wsp(&source)?;
    let playback = fs::read(play)?;
    let reader = reel::Decoder::new(&playback)?;
    let n = reader.index().len();
    // Both streams use host workers for checksums and Zstd. Estimate the
    // split from the relative volumes, allowing more time per byte for
    // adaptive encoding than for ordered packing.
    let encode_bytes: u64 = drawings.iter().map(|d| d.records.len() as u64).sum();
    let decode_bytes: u64 = reader.index().iter().map(|e| u64::from(e.raw)).sum();
    let weight = if mode == Pairing::CpuEncode { 8 } else { 1 };
    let share = decode_bytes as f64 / (weight * encode_bytes + decode_bytes) as f64;
    let decode_workers = ((total as f64 * share).round() as usize).clamp(1, total - 1);
    drop(reader);
    let cpu_workers = requested.unwrap_or(if mode == Pairing::CpuEncode {
        total - decode_workers
    } else {
        decode_workers
    });
    rayon::ThreadPoolBuilder::new()
        .num_threads(total - cpu_workers)
        .build_global()?;
    let cpu = rayon::ThreadPoolBuilder::new()
        .num_threads(cpu_workers)
        .build()?;
    let mut gpu = open()?;
    eprintln!(
        "Duplex {mode:?} cpu_workers={cpu_workers} cuda_host_workers={}",
        total - cpu_workers
    );
    if let Some((file, dir)) = output {
        let encoded = unpack(&playback, Path::new(dir), |reader, visitor| {
            gpu.duplex(&cpu, mode, (&o, &drawings), reader, 0..n, visitor)
        })?;
        save(Path::new(file), &encoded)?;
    } else {
        let visit = |_: usize, r: &[u8]| {
            black_box(r);
            Ok(())
        };
        let run = |gpu: &mut CudaCodec, cpu: &rayon::ThreadPool, paired| -> wsp::Result<Vec<u8>> {
            let mut reader = reel::Decoder::new(&playback)?;
            if paired {
                return gpu.duplex(cpu, mode, (&o, &drawings), &mut reader, 0..n, visit);
            }
            match mode {
                Pairing::CpuEncode => {
                    let file = cpu.install(|| reel::encode_parallel(&o, &drawings))?;
                    gpu.visit(&mut reader, 0..n, visit)?;
                    Ok(file)
                }
                Pairing::CudaEncode => {
                    let file = gpu.encode(&o, &drawings)?;
                    cpu.install(move || reader.visit_parallel(0..n, visit))?;
                    Ok(file)
                }
            }
        };
        let expected = run(&mut gpu, &cpu, false)?;
        verify(&expected, Some(&source), None)?;
        // Also let each sequential job use the *whole* worker budget.
        // Construct this codec on its own pool so CUDA host stages, too,
        // use all workers. Exclude setup and the first pass as above.
        let full = rayon::ThreadPoolBuilder::new().num_threads(total).build()?;
        let full_ms = full.install(|| -> wsp::Result<_> {
            let mut device = CudaCodec::new(0)?;
            let mut samples = Vec::new();
            for pass in 0..=passes {
                let start = Instant::now();
                let file = run(&mut device, &full, false)?;
                if pass != 0 {
                    samples.push(start.elapsed());
                }
                if file != expected {
                    return Err(wsp::Error::Invalid("Full-pool output mismatch"));
                }
            }
            Ok(super::median(samples))
        })?;
        drop(full);
        run(&mut gpu, &cpu, true)?;
        let mut times = [Vec::new(), Vec::new()];
        for pass in 0..passes {
            for slot in [pass % 2, 1 - pass % 2] {
                gpu.take_stats();
                let start = Instant::now();
                let result = run(&mut gpu, &cpu, slot == 1)?;
                times[slot].push(start.elapsed());
                if result != expected {
                    return Err("Duplex output mismatch".into());
                }
            }
        }
        let [separate, paired] = times.map(super::median);
        println!("duplex mode={mode:?} passes={passes} encode_drawings={} decode_drawings={n} bytes={} separate_ms={separate:.6} paired_ms={paired:.6} full_ms={full_ms:.6} speedup={:.3} full_speedup={:.3}",drawings.len(),expected.len(),separate/paired,full_ms/paired);
    }
    let stats = gpu.take_stats();
    eprintln!(
        "CUDA ordered={} cpu_fallback={} batches={}",
        stats.transformed, stats.fallback, stats.batches
    );
    Ok(())
}
