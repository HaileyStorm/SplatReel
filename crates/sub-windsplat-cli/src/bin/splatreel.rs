//! In-memory SplatReel packer, reader and benchmarks.
#[cfg(feature = "cuda")]
#[path = "splatreel/cuda.rs"]
mod cuda;
#[path = "splatreel/fit.rs"]
mod fit;
use std::{
    env, fs,
    hint::black_box,
    io::{Cursor, Write},
    path::Path,
    time::{Duration, Instant},
};
use sub_windsplat_core::{
    self as wsp, parallel, reel, Decoder, Drawing, Options, Timing, TrackOptions, TrackPoint,
    TreeOptions, WriteSeekSink, ZstdCodec, MAX_DRAWINGS, MAX_RECORDS,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "splatreel [--parallel] encode INPUT.wsp OUTPUT.sreel
splatreel still OUT.sreel STRIDE WIDTH HEIGHT DRAWING [FX FY CX CY]
splatreel [--parallel] pack OUT.sreel STRIDE WIDTH HEIGHT FPS_NUM/FPS_DEN GROUP timeline.tsv
splatreel [--threads N] human-fit OUT.sreel WIDTH HEIGHT FPS_NUM/FPS_DEN GROUP timeline.tsv [GUIDE.raw|GUIDE.sreel]
splatreel [--threads N] scene-fit OUT.sreel WIDTH HEIGHT FPS_NUM/FPS_DEN GROUP timeline.tsv [GUIDE.raw|GUIDE.sreel]
splatreel [--threads N] portrait-fit OUT.sreel WIDTH HEIGHT FPS_NUM/FPS_DEN GROUP timeline.tsv
splatreel [--parallel] unpack INPUT.sreel NEW_DIR
splatreel extract INPUT.sreel TICK NEW_FILE
splatreel verify INPUT.sreel [REFERENCE.wsp]
splatreel [--parallel] bench INPUT.wsp [REPEATS]
splatreel [--parallel] baseline INPUT.wsp [REPEATS [LEVEL]]
splatreel [--parallel] compare INPUT.wsp [REPEATS [LEVEL]]
splatreel [--threads N] duplex [--cpu-workers K] cpu-encode|cuda-encode IN.wsp OUT.sreel PLAY.sreel NEW_DIR
splatreel [--threads N] duplex-bench [--cpu-workers K] cpu-encode|cuda-encode IN.wsp PLAY.sreel [REPEATS]

Timeline: tick hold cut lens0 lens1 lens2 lens3 path (relative to timeline).
WSP timings use SubWindSplat (Rust).
bench times SplatReel encode and both decoders; baseline times SubWindSplat encode; compare
alternates both encoders, then times both decoders. Full in-memory passes,
median of 3 by default. --parallel also times prefetch with the same Rayon pool.
Use --threads N in place of --parallel to set the Rayon pool size explicitly.
Insert --ordered for device playback, --human for portrait compression trials,
or --best to try both predictors and spend extra time reducing file size.
human-fit and scene-fit read RGBA8, optional .glr triples and a .mask detail map
(one byte per pixel, optional). A guide is a 16-byte drawing or a SplatReel clip
of registered references. scene-fit also requires positive uint16 little-endian
Z in millimetres at every pixel in a sibling .depth file.
portrait-fit reads RGBA8 and a matching 729-point .splat beside each image.
With the cuda build, insert --cuda before encode, still, pack, human-fit, scene-fit, portrait-fit, unpack, extract,
verify or bench. CUDA uses the faster-to-plan ordered profile, which can cost space.
The decoder handles other packet kinds on the CPU. Duplex requires the cuda build.
It encodes one source while the other device decodes a separate clip. Give CUDA
an ordered clip for GPU playback. --threads sets the total Rayon worker budget.
--cpu-workers reserves K for the CPU job and leaves N-K for CUDA host work.
Both encoders keep input keys as cuts. LEVEL sets WSP effort (16 for WSP2,
9 for WSP3–6 by default).";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Profile {
    Adaptive,
    Ordered,
    Human,
    Best,
}

fn encode(
    o: &Options,
    draws: &[Drawing],
    parallel: bool,
    profile: Profile,
) -> wsp::Result<Vec<u8>> {
    match (parallel, profile) {
        (false, Profile::Adaptive) => reel::encode(o, draws),
        (true, Profile::Adaptive) => reel::encode_parallel(o, draws),
        (false, Profile::Ordered) => reel::encode_ordered(o, draws),
        (false, Profile::Best) => reel::encode_best(o, draws),
        (true, Profile::Best) => reel::encode_best_parallel(o, draws),
        (false, Profile::Human) => reel::encode_human(o, draws),
        (true, Profile::Human) => reel::encode_human_parallel(o, draws),
        (true, Profile::Ordered) => reel::encode_ordered_parallel(o, draws),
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

struct Row {
    timing: Timing,
    cut: bool,
    path: std::path::PathBuf,
}

fn timeline(path: &Path, options: &Options) -> Result<Vec<Row>> {
    wsp::wire::validate_options(options)?;
    let mut drawings = Vec::new();
    let parent = path.parent().unwrap_or(Path::new(""));
    let mut prev = None;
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
        let timing = Timing { frame, hold, lens };
        wsp::wire::validate_timing(&timing, prev.as_ref())?;
        prev = Some(wsp::Entry {
            timing,
            ..Default::default()
        });
        drawings.push(Row {
            timing,
            path: parent.join(rest),
            cut,
        });
    }
    Ok(drawings)
}

fn load_drawing(row: Row, options: &Options) -> Result<Drawing> {
    let len = fs::metadata(&row.path)?.len();
    let stride = u64::from(options.stride);
    if len == 0 || len > u64::from(MAX_RECORDS) * stride || !len.is_multiple_of(stride) {
        return Err(format!("Invalid drawing: {}", row.path.display()).into());
    }
    Ok(Drawing {
        timing: row.timing,
        records: fs::read(row.path)?,
        cut: row.cut,
    })
}

fn records(path: &Path, options: &Options) -> Result<Vec<Drawing>> {
    timeline(path, options)?
        .into_iter()
        .map(|row| load_drawing(row, options))
        .collect()
}

enum Engine {
    Cpu {
        parallel: bool,
        profile: Profile,
    },
    #[cfg(feature = "cuda")]
    Cuda(Box<splatreel_cuda::CudaCodec>),
}

impl Engine {
    fn pack(&mut self, options: &Options, drawings: &[Drawing]) -> wsp::Result<Vec<u8>> {
        match self {
            Self::Cpu { parallel, profile } => encode(options, drawings, *parallel, *profile),
            #[cfg(feature = "cuda")]
            Self::Cuda(gpu) => gpu.encode(options, drawings),
        }
    }

    fn visit(
        &mut self,
        d: &mut reel::Decoder<'_>,
        range: std::ops::Range<usize>,
        visit: impl Fn(usize, &[u8]) -> wsp::Result<()> + Sync,
    ) -> wsp::Result<()> {
        match self {
            Self::Cpu { parallel: true, .. } => d.visit_parallel(range, visit),
            Self::Cpu {
                parallel: false, ..
            } => {
                for i in range {
                    visit(i, d.decode(i)?)?;
                }
                Ok(())
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(gpu) => gpu.visit(d, range, visit),
        }
    }
}

type Visitor<'a> = dyn Fn(usize, &[u8]) -> wsp::Result<()> + Sync + 'a;

fn unpack<T>(
    data: &[u8],
    dir: &Path,
    run: impl FnOnce(&mut reel::Decoder<'_>, &Visitor<'_>) -> wsp::Result<T>,
) -> Result<T> {
    let mut d = reel::Decoder::new(data)?;
    fs::create_dir(dir)?;
    let mut list = fs::File::create_new(dir.join("timeline.tsv"))?;
    let ext = if d.options().stride == 32 {
        "splat"
    } else {
        "raw"
    };
    let n = d.index().len();
    let result = run(&mut d, &|i, records| {
        let mut f = fs::File::create_new(dir.join(format!("{i:07}.{ext}")))?;
        f.write_all(records)?;
        f.flush()?;
        Ok(())
    })?;
    for i in 0..n {
        let name = format!("{i:07}.{ext}");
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
        "Repack: splatreel pack OUT.sreel {} {} {} {}/{} {} \"{}\"",
        o.stride,
        o.width,
        o.height,
        o.fps_num,
        o.fps_den,
        o.group,
        dir.join("timeline.tsv").display()
    );
    Ok(result)
}

fn verify(data: &[u8], reference: Option<&[u8]>, order: Option<&[usize]>) -> Result<()> {
    let mut d = reel::Decoder::new(data)?;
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
                    let mut d = reel::Decoder::new(packed)?;
                    for &i in &order {
                        black_box(d.decode(i)?);
                    }
                }
                times[slot].push(start.elapsed());
            }
        }
        let [wsp, reel] = times.map(median);
        println!("{name}_ms wsp={wsp:.6} reel={reel:.6}");
        let raw: usize = draws.iter().map(|d| d.records.len()).sum();
        println!(
            "SplatReel {name}: {:.1} MB/s, {:.3} ms/drawing",
            raw as f64 / (reel * 1000.0),
            reel / count as f64
        );
    }
    // Draw-level timestamps are kept off the full-pass benchmark clock.
    let mut latency = Vec::with_capacity(count);
    let mut tails = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let mut d = reel::Decoder::new(packed)?;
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
        "SplatReel sequential p95_ms={:.6} (open excluded)",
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
                reel::visit_wsp_parallel(data, 0..count, visit)
            } else {
                reel::Decoder::new(packed)?.visit_parallel(0..count, visit)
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
        let [wsp, reel] = times.map(median);
        println!("prefetch_ms wsp={wsp:.3} reel={reel:.3}");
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
fn bench(
    cmd: &str,
    data: &[u8],
    repeats: usize,
    level: Option<i32>,
    parallel: bool,
    profile: Profile,
) -> Result<()> {
    println!("WSP baseline: SubWindSplat (Rust)");
    let (o, draws) = from_wsp(data)?;
    let version = Decoder::from_slice_zstd(data)?.version();
    let baseline = Options {
        level: level.unwrap_or(if version == 2 { 16 } else { 9 }),
        motion: o.lattice,
        ..o.clone()
    };
    let mode = if parallel { "parallel" } else { "1T" };
    let (mut wsp_bytes, mut reel_bytes) = (Vec::new(), Vec::new());
    let (mut wsp_times, mut reel_times) = (Vec::new(), Vec::new());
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
                let next = encode(&o, &draws, parallel, profile)?;
                reel_times.push(start.elapsed());
                reel_bytes = next;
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
    if !reel_times.is_empty() {
        if parallel && encode(&o, &draws, false, profile)? != reel_bytes {
            return Err("Parallel SplatReel stream differs from serial output".into());
        }
        let raw: usize = draws.iter().map(|d| d.records.len()).sum();
        let ms = median(reel_times);
        println!(
            "bytes raw={raw} wsp={} reel={}  reel_encode_ms={ms:.6}  passes={repeats} mode={mode}",
            data.len(),
            reel_bytes.len()
        );
        println!(
            "SplatReel: {:.2}:1, {:.1} MB/s encode, {} drawings",
            raw as f64 / reel_bytes.len() as f64,
            raw as f64 / (ms * 1000.0),
            draws.len()
        );
        bench_decode(data, &reel_bytes, &draws, repeats, parallel)?;
    }
    Ok(())
}

fn run() -> Result<()> {
    let argv: Vec<_> = env::args().skip(1).collect();
    let (parallel, threads, rest) = match argv.first().map(String::as_str) {
        Some("--parallel") => (true, None, &argv[1..]),
        Some("--threads") => {
            let n: std::num::NonZeroUsize = argv.get(1).ok_or(USAGE)?.parse()?;
            (true, Some(n.get()), &argv[2..])
        }
        _ => (false, None, &argv[..]),
    };
    let cuda = rest.first().is_some_and(|arg| arg == "--cuda");
    let profile = match rest.first().map(String::as_str) {
        Some("--ordered") => Profile::Ordered,
        Some("--human") => Profile::Human,
        Some("--best") => Profile::Best,
        _ => Profile::Adaptive,
    };
    let Some((cmd, args)) = rest[usize::from(cuda || profile != Profile::Adaptive)..].split_first()
    else {
        return Err(USAGE.into());
    };
    if profile != Profile::Adaptive
        && !matches!(
            cmd.as_str(),
            "encode" | "still" | "pack" | "human-fit" | "scene-fit" | "portrait-fit" | "bench"
        )
    {
        return Err(USAGE.into());
    }
    if matches!(cmd.as_str(), "duplex" | "duplex-bench") {
        #[cfg(feature = "cuda")]
        return cuda::duplex(cmd, args, threads);
        #[cfg(not(feature = "cuda"))]
        return Err(
            "Rebuild splatreel with --features cuda for simultaneous CPU/CUDA operation".into(),
        );
    }
    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()?;
    }
    if !cuda
        && parallel
        && !matches!(
            cmd.as_str(),
            "encode"
                | "pack"
                | "still"
                | "human-fit"
                | "scene-fit"
                | "portrait-fit"
                | "unpack"
                | "bench"
                | "baseline"
                | "compare"
        )
    {
        return Err(USAGE.into());
    }
    let mut engine = if cuda {
        if !matches!(
            cmd.as_str(),
            "encode"
                | "pack"
                | "still"
                | "human-fit"
                | "scene-fit"
                | "portrait-fit"
                | "unpack"
                | "extract"
                | "verify"
                | "bench"
        ) {
            return Err(USAGE.into());
        }
        #[cfg(not(feature = "cuda"))]
        return Err("Rebuild splatreel with --features cuda for NVIDIA support".into());
        #[cfg(feature = "cuda")]
        {
            Engine::Cuda(Box::new(cuda::open()?))
        }
    } else {
        Engine::Cpu { parallel, profile }
    };
    match (cmd.as_str(), args) {
        ("encode", [src, out]) => {
            let (o, draws) = from_wsp(&fs::read(src)?)?;
            save(Path::new(out), &engine.pack(&o, &draws)?)?;
        }
        ("still", [out, stride, width, height, path, camera @ ..])
            if camera.is_empty() || camera.len() == 4 =>
        {
            let o = Options {
                stride: stride.parse()?,
                width: width.parse()?,
                height: height.parse()?,
                group: 1,
                ..Options::default()
            };
            wsp::wire::validate_options(&o)?;
            let mut timing = Timing::default();
            for (dst, value) in timing.lens.iter_mut().zip(camera) {
                *dst = value.parse()?;
            }
            let row = Row {
                timing,
                path: path.into(),
                cut: true,
            };
            let drawing = load_drawing(row, &o)?;
            save(Path::new(out), &engine.pack(&o, &[drawing])?)?;
        }
        ("pack", [out, _, width, height, fps, group, path])
        | ("portrait-fit", [out, width, height, fps, group, path])
        | (
            "human-fit" | "scene-fit",
            [out, width, height, fps, group, path] | [out, width, height, fps, group, path, _],
        ) => {
            let fitting = cmd != "pack";
            let (num, den) = fps.split_once('/').unwrap_or((fps, "1"));
            let o = Options {
                stride: match cmd.as_str() {
                    "human-fit" => 16,
                    "portrait-fit" | "scene-fit" => 32,
                    _ => args[1].parse()?,
                },
                width: width.parse()?,
                height: height.parse()?,
                fps_num: num.parse()?,
                fps_den: den.parse()?,
                group: group.parse()?,
                ..Default::default()
            };
            let start = Instant::now();
            let drawings = if fitting {
                fit::read(
                    Path::new(path),
                    &o,
                    parallel,
                    args.get(6).map(Path::new),
                    cmd == "portrait-fit",
                )?
            } else {
                records(Path::new(path), &o)?
            };
            let fitted = Instant::now();
            let output = engine.pack(&o, &drawings)?;
            if fitting {
                let bytes: usize = drawings.iter().map(|d| d.records.len()).sum();
                println!(
                    "fitted drawings={} raw={} reel={} load_fit_ms={:.3} encode_ms={:.3}",
                    drawings.len(),
                    bytes,
                    output.len(),
                    (fitted - start).as_secs_f64() * 1000.,
                    fitted.elapsed().as_secs_f64() * 1000.
                );
            }
            save(Path::new(out), &output)?;
        }
        ("unpack", [src, dir]) => unpack(&fs::read(src)?, Path::new(dir), |d, visitor| {
            engine.visit(d, 0..d.index().len(), visitor)
        })?,
        ("extract", [src, tick, out]) => {
            let data = fs::read(src)?;
            let mut d = reel::Decoder::new(&data)?;
            let i = d.find(tick.parse()?)?;
            engine.visit(&mut d, i..i + 1, |_, records| {
                fs::File::create_new(out)?.write_all(records)?;
                Ok(())
            })?;
        }
        ("verify", [src] | [src, _]) => {
            let reference = args.get(1).map(fs::read).transpose()?;
            let data = fs::read(src)?;
            #[cfg(feature = "cuda")]
            if let Engine::Cuda(gpu) = &mut engine {
                let mut reader = reel::Decoder::new(&data)?;
                let mut cpu = reel::Decoder::new(&data)?;
                let n = reader.index().len();
                gpu.visit(&mut reader, 0..n, |i, bytes| {
                    if cpu.decode(i)? != bytes {
                        return Err(wsp::Error::Invalid("CUDA verification mismatch"));
                    }
                    Ok(())
                })?;
            }
            verify(&data, reference.as_deref(), None)?;
        }
        ("bench", [src] | [src, _]) | ("baseline" | "compare", [src] | [src, _] | [src, _, _]) => {
            let repeats = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or(3);
            if repeats == 0 {
                return Err("REPEATS must be positive".into());
            }
            let data = fs::read(src)?;
            let level = args.get(2).map(|s| s.parse()).transpose()?;
            #[cfg(feature = "cuda")]
            if let Engine::Cuda(gpu) = &mut engine {
                return cuda::bench(gpu, &data, repeats);
            }
            bench(cmd, &data, repeats, level, parallel, profile)?;
        }
        ("--help" | "-h", []) => println!("{USAGE}"),
        _ => return Err(USAGE.into()),
    }
    #[cfg(feature = "cuda")]
    if let Engine::Cuda(gpu) = &mut engine {
        let stats = gpu.take_stats();
        eprintln!(
            "CUDA ordered={} cpu_fallback={} batches={}",
            stats.transformed, stats.fallback, stats.batches
        );
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("splatreel: {e}");
        std::process::exit(1);
    }
}
