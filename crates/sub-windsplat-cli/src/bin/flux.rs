//! In-memory FLX2 packer, FLX1/2 reader and CPU comparison with Rust SubWindSplat.
use std::{
    env, fs,
    hint::black_box,
    io::{Cursor, Write},
    path::Path,
    time::{Duration, Instant},
};
use sub_windsplat_core::{
    self as wsp, flux, parallel, Decoder, Drawing, Options, Timing, TrackOptions, TrackPoint,
    TreeOptions, WriteSeekSink, ZstdCodec, MAX_DRAWINGS, MAX_RECORDS,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "flux [--parallel] encode INPUT.wsp OUTPUT.flux
flux [--parallel] pack OUT.flux STRIDE WIDTH HEIGHT FPS_NUM/FPS_DEN GROUP timeline.tsv
flux [--parallel] unpack INPUT.flux NEW_DIR
flux extract INPUT.flux TICK NEW_FILE
flux verify INPUT.flux [REFERENCE.wsp]
flux [--parallel] bench INPUT.wsp [REPEATS]
flux [--parallel] baseline INPUT.wsp [REPEATS [LEVEL]]
flux [--parallel] compare INPUT.wsp [REPEATS [LEVEL]]

Timeline: tick hold cut lens0 lens1 lens2 lens3 path (relative to timeline).
WSP timings use SubWindSplat (Rust), not upstream WindSplat (C++17).
bench times Flux encode and both decoders; baseline times SubWindSplat encode; compare
alternates both encoders, then times both decoders. Full in-memory passes,
median of 3 by default. --parallel also times prefetch with the same Rayon pool.
Both encoders keep input keys as cuts. LEVEL sets WSP effort (16 for WSP2,
9 for WSP3–6 by default).";

fn encode(o: &Options, draws: &[Drawing], parallel: bool) -> wsp::Result<Vec<u8>> {
    if parallel {
        flux::encode_parallel(o, draws)
    } else {
        flux::encode(o, draws)
    }
}

fn save(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = fs::File::create_new(path)?;
    file.write_all(bytes)?;
    file.flush()?;
    Ok(())
}

fn from_wsp(data: &[u8]) -> Result<(Options, Vec<Drawing>)> {
    let mut d = Decoder::from_slice_zstd(data)?;
    let mut drawings = Vec::with_capacity(d.index().len());
    for i in 0..d.index().len() {
        let e = d.index()[i];
        drawings.push(Drawing {
            timing: e.timing,
            cut: e.key as usize == i,
            records: d.decode(i)?.to_vec(),
        });
    }
    Ok((d.options().clone(), drawings))
}

fn timeline(path: &Path, options: &Options) -> Result<Vec<Drawing>> {
    wsp::wire::validate_options(options)?;
    let mut drawings = Vec::new();
    let parent = path.parent().unwrap_or(Path::new(""));
    for (i, line) in fs::read_to_string(path)?.lines().enumerate() {
        let mut rest = line.trim_start();
        if rest.is_empty() || rest.starts_with('#') {
            continue;
        }
        let mut token = || {
            let (head, tail) = rest
                .split_once(char::is_whitespace)
                .ok_or_else(|| format!("Incomplete timeline row {}", i + 1))?;
            rest = tail.trim_start();
            Ok::<_, String>(head)
        };
        let frame = token()?.parse()?;
        let hold = token()?.parse()?;
        let cut = match token()? {
            "0" => false,
            "1" => true,
            _ => return Err(format!("Invalid cut on row {}", i + 1).into()),
        };
        let mut lens = [0.; 4];
        for value in &mut lens {
            *value = token()?.parse()?;
        }
        if rest.is_empty() || drawings.len() >= MAX_DRAWINGS as usize {
            return Err(format!("Invalid timeline row {}", i + 1).into());
        }
        let file = parent.join(rest);
        let len = fs::metadata(&file)?.len();
        let stride = u64::from(options.stride);
        if len == 0 || len > u64::from(MAX_RECORDS) * stride || !len.is_multiple_of(stride) {
            return Err(format!("Invalid drawing: {}", file.display()).into());
        }
        drawings.push(Drawing {
            timing: Timing { frame, hold, lens },
            records: fs::read(file)?,
            cut,
        });
    }
    Ok(drawings)
}

fn unpack(data: &[u8], dir: &Path, parallel: bool) -> Result<()> {
    let mut d = flux::Decoder::new(data)?;
    fs::create_dir(dir)?;
    let mut list = fs::File::create_new(dir.join("timeline.tsv"))?;
    let ext = if d.options().stride == 32 {
        "splat"
    } else {
        "raw"
    };
    if parallel {
        d.visit_parallel(0..d.index().len(), |i, records| {
            let mut f = fs::File::create_new(dir.join(format!("{i:07}.{ext}")))?;
            f.write_all(records)?;
            f.flush()?;
            Ok(())
        })?;
    }
    for i in 0..d.index().len() {
        let name = format!("{i:07}.{ext}");
        if !parallel {
            save(&dir.join(&name), d.decode(i)?)?;
        }
        let e = &d.index()[i];
        let t = e.timing;
        write!(
            list,
            "{}\t{}\t{}",
            t.frame,
            t.hold,
            u8::from(e.key as usize == i)
        )?;
        for f in t.lens {
            write!(list, "\t{f}")?;
        }
        writeln!(list, "\t{name}")?;
    }
    list.flush()?;
    let o = d.options();
    println!(
        "Repack: flux pack OUT.flux {} {} {} {}/{} {} \"{}\"",
        o.stride,
        o.width,
        o.height,
        o.fps_num,
        o.fps_den,
        o.group,
        dir.join("timeline.tsv").display()
    );
    Ok(())
}

fn verify(data: &[u8], reference: Option<&[u8]>, order: Option<&[usize]>) -> Result<()> {
    let mut d = flux::Decoder::new(data)?;
    let mut original = reference.map(Decoder::from_slice_zstd).transpose()?;
    let n = d.index().len();
    if let Some(src) = &original {
        let header = |o: &Options| (o.stride, o.width, o.height, o.fps_num, o.fps_den, o.group);
        if header(src.options()) != header(d.options()) || src.index().len() != n {
            return Err("Stream metadata mismatch".into());
        }
    }
    for pos in 0..n {
        let i = order.map_or(pos, |indices| indices[pos]);
        let e = d.index()[i];
        let bytes = d.decode(i)?;
        if let Some(src) = &mut original {
            let other = src.index()[i];
            if e.timing.frame != other.timing.frame
                || e.timing.hold != other.timing.hold
                || e.timing.lens.map(f32::to_bits) != other.timing.lens.map(f32::to_bits)
                || (other.key as usize == i && e.key as usize != i)
                || bytes != src.decode(i)?
            {
                return Err(format!("Reference mismatch at drawing {i}").into());
            }
        }
    }
    let check = if original.is_some() {
        "exact WSP records and metadata"
    } else {
        "checksums"
    };
    println!("Verified {n} drawings: {check}");
    Ok(())
}

fn median(mut samples: Vec<Duration>) -> f64 {
    samples.sort_unstable();
    let n = samples.len();
    (samples[(n - 1) / 2].as_secs_f64() + samples[n / 2].as_secs_f64()) * 500.
}

fn bench_decode(
    data: &[u8],
    packed: &[u8],
    draws: &[Drawing],
    repeats: usize,
    parallel: bool,
) -> Result<()> {
    let count = draws.len();
    let seq: Vec<_> = (0..count).collect();
    let mut shuffled = seq.clone();
    let mut state = 0x1551_cafe_u32;
    for i in (1..seq.len()).rev() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        shuffled.swap(i, state as usize % (i + 1));
    }
    verify(packed, Some(data), Some(&shuffled))?;
    for (name, order) in [("sequential", seq), ("shuffled", shuffled)] {
        let mut times = [Vec::new(), Vec::new()];
        // Fresh reference caches on every pass; alternate the first codec.
        for r in 0..repeats {
            for slot in [r % 2, 1 - r % 2] {
                let start = Instant::now();
                if slot == 0 {
                    let mut d = Decoder::from_slice_zstd(data)?;
                    for &i in &order {
                        black_box(d.decode(i)?);
                    }
                } else {
                    let mut d = flux::Decoder::new(packed)?;
                    for &i in &order {
                        black_box(d.decode(i)?);
                    }
                }
                times[slot].push(start.elapsed());
            }
        }
        let [wsp, flux] = times.map(median);
        println!("{name}_ms wsp={wsp:.6} flux={flux:.6}");
        let raw: usize = draws.iter().map(|d| d.records.len()).sum();
        println!(
            "Flux {name}: {:.1} MB/s, {:.3} ms/drawing",
            raw as f64 / (flux * 1000.0),
            flux / count as f64
        );
    }
    // Draw-level timestamps are kept off the full-pass benchmark clock.
    let mut latency = Vec::with_capacity(count);
    let mut tails = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let mut d = flux::Decoder::new(packed)?;
        latency.clear();
        for i in 0..count {
            let start = Instant::now();
            black_box(d.decode(i)?);
            latency.push(start.elapsed());
        }
        tails.push(
            *latency
                .select_nth_unstable((count * 95).div_ceil(100) - 1)
                .1,
        );
    }
    println!(
        "Flux sequential p95_ms={:.6} (open excluded)",
        median(tails)
    );
    if parallel {
        let mut times = [Vec::new(), Vec::new()];
        let pass = |slot: usize, check: bool| -> wsp::Result<()> {
            let visit = |i: usize, r: &[u8]| {
                if check && draws[i].records != r {
                    return Err(wsp::Error::Invalid("Prefetch mismatch"));
                }
                black_box(r);
                Ok(())
            };
            if slot == 0 {
                flux::visit_wsp_parallel(data, 0..count, visit)
            } else {
                flux::Decoder::new(packed)?.visit_parallel(0..count, visit)
            }
        };
        pass(0, true)?;
        pass(1, true)?;
        for r in 0..repeats {
            for slot in [r % 2, 1 - r % 2] {
                let start = Instant::now();
                pass(slot, false)?;
                times[slot].push(start.elapsed());
            }
        }
        let [wsp, flux] = times.map(median);
        println!("prefetch_ms wsp={wsp:.3} flux={flux:.3}");
    }
    Ok(())
}

fn encode_wsp(
    o: &Options,
    version: u32,
    mut input: Vec<Drawing>,
    parallel: bool,
) -> Result<Vec<u8>> {
    let n = input.len() as u32;
    let source = |i: u32| Ok(std::mem::take(&mut input[i as usize]));
    let mut cursor = Cursor::new(Vec::new());
    if parallel {
        parallel::encode_parallel(&mut WriteSeekSink(&mut cursor), o, n, source)?;
    } else {
        wsp::encode(&mut cursor, o, n, source)?;
    }
    let mut stream = cursor.into_inner();
    let tree = TreeOptions {
        level: o.level,
        tight: false,
    };
    let track = TrackOptions {
        level: o.level,
        ..Default::default()
    };
    let observe = None::<fn(u32, &[TrackPoint])>;
    for stage in 4..=version {
        let mut out = Vec::new();
        let z = ZstdCodec::new()?;
        match (stage, parallel) {
            (4, true) => {
                parallel::track_parallel(&mut out, stream, z, &track, observe)?;
            }
            (5, true) => {
                parallel::tree_parallel(&mut out, stream, z, &tree)?;
            }
            (6, true) => {
                parallel::accelerate_parallel(&mut out, stream, z, &tree)?;
            }
            (4, false) => {
                wsp::track_with(&mut out, stream, z, &mut ZstdCodec::new()?, &track, observe)?;
            }
            (5, false) => {
                wsp::tree_with(&mut out, stream, z, &mut ZstdCodec::new()?, &tree)?;
            }
            (6, false) => {
                wsp::accelerate_with(&mut out, stream, z, &mut ZstdCodec::new()?, &tree)?;
            }
            _ => unreachable!(),
        }
        stream = out;
    }
    Ok(stream)
}

// The WSP index cannot distinguish an authored cut from an encoder-chosen key.
// Give the two encoders the same cut schedule, as exported by 'wsp unpack'.
fn bench(cmd: &str, data: &[u8], repeats: usize, level: Option<i32>, parallel: bool) -> Result<()> {
    println!("WSP baseline: SubWindSplat (Rust)");
    let (o, draws) = from_wsp(data)?;
    let version = Decoder::from_slice_zstd(data)?.version();
    let baseline = Options {
        level: level.unwrap_or(if version == 2 { 16 } else { 9 }),
        motion: o.lattice,
        ..o.clone()
    };
    let mode = if parallel { "parallel" } else { "1T" };
    let (mut wsp_bytes, mut flux_bytes) = (Vec::new(), Vec::new());
    let (mut wsp_times, mut flux_times) = (Vec::new(), Vec::new());
    for r in 0..repeats {
        for slot in [r % 2, 1 - r % 2] {
            if slot == 0 && cmd != "bench" {
                // WSP takes ownership of each drawing. Prepare inputs off-clock.
                let input = draws.clone();
                let start = Instant::now();
                let next = encode_wsp(&baseline, version, input, parallel)?;
                wsp_times.push(start.elapsed());
                wsp_bytes = next;
            } else if slot == 1 && cmd != "baseline" {
                let start = Instant::now();
                let next = encode(&o, &draws, parallel)?;
                flux_times.push(start.elapsed());
                flux_bytes = next;
            }
        }
    }
    if !wsp_times.is_empty() {
        let mut d = Decoder::from_slice_zstd(&wsp_bytes)?;
        for (i, draw) in draws.iter().enumerate() {
            if d.index()[i].timing != draw.timing || d.decode(i)? != draw.records {
                return Err(format!("WSP round-trip mismatch at drawing {i}").into());
            }
        }
        println!("WSP{version} {mode} level={} group={} motion={} passes={repeats} bytes={} identical_stream={} encode_ms={:.6}",
                 baseline.level, baseline.group, baseline.motion, wsp_bytes.len(), wsp_bytes == data, median(wsp_times));
    }
    if !flux_times.is_empty() {
        if parallel && flux::encode(&o, &draws)? != flux_bytes {
            return Err("Parallel Flux stream differs from serial output".into());
        }
        let raw: usize = draws.iter().map(|d| d.records.len()).sum();
        let ms = median(flux_times);
        println!(
            "bytes raw={raw} wsp={} flux={}  flux_encode_ms={ms:.6}  passes={repeats} mode={mode}",
            data.len(),
            flux_bytes.len()
        );
        println!(
            "Flux: {:.2}:1, {:.1} MB/s encode, {} drawings",
            raw as f64 / flux_bytes.len() as f64,
            raw as f64 / (ms * 1000.0),
            draws.len()
        );
        bench_decode(data, &flux_bytes, &draws, repeats, parallel)?;
    }
    Ok(())
}

fn run() -> Result<()> {
    let argv: Vec<_> = env::args().skip(1).collect();
    let parallel = argv.first().is_some_and(|s| s == "--parallel");
    let Some((cmd, args)) = argv[usize::from(parallel)..].split_first() else {
        return Err(USAGE.into());
    };
    if parallel
        && !matches!(
            cmd.as_str(),
            "encode" | "pack" | "unpack" | "bench" | "baseline" | "compare"
        )
    {
        return Err(USAGE.into());
    }
    match (cmd.as_str(), args) {
        ("encode", [src, out]) => {
            let (o, draws) = from_wsp(&fs::read(src)?)?;
            save(Path::new(out), &encode(&o, &draws, parallel)?)?;
        }
        ("pack", [out, stride, width, height, fps, group, path]) => {
            let (num, den) = fps.split_once('/').unwrap_or((fps, "1"));
            let o = Options {
                stride: stride.parse()?,
                width: width.parse()?,
                height: height.parse()?,
                fps_num: num.parse()?,
                fps_den: den.parse()?,
                group: group.parse()?,
                ..Default::default()
            };
            let drawings = timeline(Path::new(path), &o)?;
            save(Path::new(out), &encode(&o, &drawings, parallel)?)?;
        }
        ("unpack", [src, dir]) => unpack(&fs::read(src)?, Path::new(dir), parallel)?,
        ("extract", [src, tick, out]) => {
            let data = fs::read(src)?;
            let mut d = flux::Decoder::new(&data)?;
            let i = d.find(tick.parse()?)?;
            save(Path::new(out), d.decode(i)?)?;
        }
        ("verify", [src] | [src, _]) => {
            let reference = args.get(1).map(fs::read).transpose()?;
            verify(&fs::read(src)?, reference.as_deref(), None)?;
        }
        ("bench", [src] | [src, _]) | ("baseline" | "compare", [src] | [src, _] | [src, _, _]) => {
            let repeats = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(3);
            if repeats == 0 {
                return Err("REPEATS must be positive".into());
            }
            let data = fs::read(src)?;
            let level = args.get(2).map(|s| s.parse()).transpose()?;
            bench(cmd, &data, repeats, level, parallel)?;
        }
        ("--help" | "-h", []) => println!("{USAGE}"),
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("flux: {e}");
        std::process::exit(1);
    }
}
