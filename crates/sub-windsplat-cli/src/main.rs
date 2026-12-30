use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use sub_windsplat_core::{
    accelerate, encode, parallel, track, tree, Decoder, Drawing, Error, FastStats, FileSource,
    FrameDecoder, Options, Result, Stats, Timing, TrackOptions, TrackStats, TreeOptions,
    TreeStats, WriteSeekSink, ZstdCodec, MAX_RECORDS,
};

const HELP: &str = "\
SubWindSplat 0.6.1  |  lossless animated splat streams (WSP2-WSP6)
sub-windsplat pack OUT.wsp [options] FRAME...
sub-windsplat pack OUT.wsp [options] --timeline SHOT.tsv
sub-windsplat track IN.wsp OUT.wsp [--cut TICK ...] [--level N] [--tight] [--parallel]
sub-windsplat tree IN.wsp OUT.wsp [--level N] [--tight] [--parallel]
sub-windsplat accelerate IN.wsp OUT.wsp [--level N] [--tight] [--no-growth] [--parallel]
sub-windsplat info [--decoder zstd|ruzstd] IN.wsp
sub-windsplat verify [--decoder zstd|ruzstd] IN.wsp
sub-windsplat bench [--decoder zstd|ruzstd] IN.wsp
sub-windsplat extract [--decoder zstd|ruzstd] IN.wsp TICK OUT
sub-windsplat unpack [--decoder zstd|ruzstd] IN.wsp NEW_DIR
sub-windsplat compare IN.wsp LEVEL [--whole] [--temporal]

Options before the first frame (pack):
  --stride 32|16   bytes per record, default 32
  --fps N[/D]      ticks per second, default 24
  --grid W H       registration size, default 1920 1080
  --group N        max drawings per keyframe, 1 to 64
  --level N        Zstd effort, 1 to 19
  --tight          retry chosen packets at Zstd levels 19 and 22
  --plan           optimize reference groups (--lattice, --group 1..4)
  --lattice        WSP3, two-layer prediction (requires --stride 16)
  --motion         test 32 pixel motion blocks on registered input
  --parallel       use rayon multi-threaded encoding (bit-exact with 1T)
  --               end of options
Options for accelerate:
  --no-growth      reject an accelerated stream larger than its WSP5 input
Timeline rows: tick hold cut lens0 lens1 lens2 lens3 path (relative to timeline).
";

fn err(msg: impl Into<String>) -> Error {
    Error::Message(msg.into())
}

fn parse_u32(s: &str) -> Result<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return Err(err("Expected unsigned integer"));
    }
    s.parse::<u32>()
        .map_err(|_| err("Integer exceeds 32 bits"))
}

fn fresh(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        _ => Err(err(format!("Choose a new output: {}", path.display()))),
    }
}

struct Input {
    when: Timing,
    cut: bool,
    file: PathBuf,
}

fn load_drawing(x: &Input, stride: u32) -> Result<Drawing> {
    let data = fs::read(&x.file)
        .map_err(|_| err(format!("Invalid or missing frame: {}", x.file.display())))?;
    let max_bytes = stride as usize * MAX_RECORDS as usize;
    if data.is_empty() || data.len() > max_bytes || data.len() % stride as usize != 0 {
        return Err(err(format!(
            "Invalid or missing frame: {}",
            x.file.display()
        )));
    }
    Ok(Drawing {
        timing: x.when,
        records: data,
        cut: x.cut,
    })
}

fn output_file<F>(path: &Path, write_fn: F) -> Result<()>
where
    F: FnOnce(&mut File) -> Result<()>,
{
    fresh(path)?;
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".partial");
    let tmp_dir = PathBuf::from(tmp);
    fs::create_dir(&tmp_dir).map_err(|_| err("Busy or stale .partial directory"))?;
    let scratch = tmp_dir.join("stream");
    let res = (|| -> Result<()> {
        let mut f = File::create(&scratch)?;
        write_fn(&mut f)?;
        f.flush()?;
        drop(f);
        fs::hard_link(&scratch, path)?;
        Ok(())
    })();
    let _ = fs::remove_file(&scratch);
    let _ = fs::remove_dir(&tmp_dir);
    res
}

fn save_file(path: &Path, data: &[u8]) -> Result<()> {
    fresh(path)?;
    let mut f = File::create(path)?;
    f.write_all(data)?;
    f.flush()?;
    Ok(())
}

fn duration_seconds<D: FrameDecoder>(d: &Decoder<FileSource, D>) -> f64 {
    let ix = d.index();
    let o = d.options();
    let ticks =
        u64::from(ix.last().unwrap().timing.frame) + u64::from(ix.last().unwrap().timing.hold)
            - u64::from(ix.first().unwrap().timing.frame);
    (ticks as f64) * f64::from(o.fps_den) / f64::from(o.fps_num)
}

fn cmd_pack(args: &[String]) -> Result<()> {
    if args.len() < 4 {
        return Err(err("Use sub-windsplat --help"));
    }
    let out_path = PathBuf::from(&args[2]);
    let mut o = Options::default();
    let mut parallel_mode = false;
    let mut files: Vec<Input> = Vec::new();
    let mut i = 3usize;
    let next_arg = |i: &mut usize| -> Result<&str> {
        if *i >= args.len() {
            return Err(err("Missing option argument"));
        }
        let s = args[*i].as_str();
        *i += 1;
        Ok(s)
    };

    while i < args.len() && args[i].starts_with("--") {
        let flag = next_arg(&mut i)?;
        if flag == "--" {
            break;
        }
        match flag {
            "--stride" => o.stride = parse_u32(next_arg(&mut i)?)?,
            "--grid" => {
                o.width = parse_u32(next_arg(&mut i)?)?;
                o.height = parse_u32(next_arg(&mut i)?)?;
            }
            "--fps" => {
                let s = next_arg(&mut i)?;
                if let Some((a, b)) = s.split_once('/') {
                    o.fps_num = parse_u32(a)?;
                    o.fps_den = parse_u32(b)?;
                } else {
                    o.fps_num = parse_u32(s)?;
                    o.fps_den = 1;
                }
            }
            "--level" => o.level = parse_u32(next_arg(&mut i)?)? as i32,
            "--group" => o.group = parse_u32(next_arg(&mut i)?)?,
            "--tight" => o.tight = true,
            "--plan" => o.plan = true,
            "--lattice" => o.lattice = true,
            "--motion" => o.motion = true,
            "--parallel" => parallel_mode = true,
            "--timeline" => {
                let path = PathBuf::from(next_arg(&mut i)?);
                if i != args.len() {
                    return Err(err("Timeline must replace frame arguments"));
                }
                let file = File::open(&path).map_err(|_| err("Missing timeline"))?;
                let reader = BufReader::new(file);
                let parent = path.parent().unwrap_or_else(|| Path::new(""));
                for line in reader.lines() {
                    let line = line?;
                    let line = line.trim_end_matches('\r');
                    if line.is_empty() || line.starts_with('#') {
                        continue;
                    }
                    let mut parts = line.split_whitespace();
                    let start = parts.next().ok_or_else(|| err("Invalid timeline row"))?;
                    let hold = parts.next().ok_or_else(|| err("Invalid timeline row"))?;
                    let cut_s = parts.next().ok_or_else(|| err("Invalid timeline row"))?;
                    let cut = match cut_s {
                        "0" => false,
                        "1" => true,
                        _ => return Err(err("Invalid timeline row")),
                    };
                    let mut lens = [0.0f32; 4];
                    for slot in &mut lens {
                        let ls = parts.next().ok_or_else(|| err("Invalid timeline row"))?;
                        *slot = ls
                            .parse::<f32>()
                            .map_err(|_| err("Invalid timeline row"))?;
                    }
                    // Remaining substring is the path (may contain spaces).
                    let name_idx = line
                        .split_whitespace()
                        .take(7)
                        .fold(0usize, |acc, tok| {
                            let rest = &line[acc..];
                            let pos = rest.find(tok).unwrap();
                            acc + pos + tok.len()
                        });
                    let name = line[name_idx..].trim_start();
                    if name.is_empty() {
                        return Err(err("Invalid timeline row"));
                    }
                    files.push(Input {
                        when: Timing {
                            frame: parse_u32(start)?,
                            hold: parse_u32(hold)?,
                            lens,
                        },
                        cut,
                        file: parent.join(name),
                    });
                }
            }
            _ => return Err(err(format!("Unknown option {flag}"))),
        }
    }

    while i < args.len() {
        let idx = files.len() as u32;
        files.push(Input {
            when: Timing {
                frame: idx,
                hold: 1,
                lens: [0.0; 4],
            },
            cut: false,
            file: PathBuf::from(&args[i]),
        });
        i += 1;
    }
    if files.is_empty() {
        return Err(err("Supply at least one frame"));
    }

    let mut stats = Stats::default();
    output_file(&out_path, |f| {
        if parallel_mode {
            let mut sink = WriteSeekSink(f);
            stats = parallel::encode_parallel(&mut sink, &o, files.len() as u32, |k| {
                load_drawing(&files[k as usize], o.stride)
            })?;
        } else {
            stats = encode(f, &o, files.len() as u32, |k| {
                load_drawing(&files[k as usize], o.stride)
            })?;
        }
        Ok(())
    })?;

    println!(
        "{} drawings, {} keys, {} registered, {} records\n{} raw bytes, {} {} {} stream bytes",
        files.len(),
        stats.keys,
        stats.spatial,
        stats.records,
        stats.uncompressed,
        stats.intra,
        if o.tight {
            "intra bytes before sweep,"
        } else {
            "intra bytes,"
        },
        stats.encoded
    );
    Ok(())
}

fn cmd_track(args: &[String]) -> Result<()> {
    if args.len() < 4 {
        return Err(err("Expected input and new output path"));
    }
    let in_path = PathBuf::from(&args[2]);
    let out_path = PathBuf::from(&args[3]);
    let mut opt = TrackOptions::default();
    let mut parallel_mode = false;
    let mut i = 4usize;
    while i < args.len() {
        match args[i].as_str() {
            "--tight" => opt.tight = true,
            "--parallel" => parallel_mode = true,
            "--cut" if i + 1 < args.len() => {
                i += 1;
                opt.cuts.push(parse_u32(&args[i])?);
            }
            "--level" if i + 1 < args.len() => {
                i += 1;
                opt.level = parse_u32(&args[i])? as i32;
            }
            flag => return Err(err(format!("Bad tracking option {flag}"))),
        }
        i += 1;
    }

    let mut t = TrackStats::default();
    output_file(&out_path, |f| {
        if parallel_mode {
            let mut sink = WriteSeekSink(f);
            let source = FileSource::open(&in_path)?;
            let z_dec = ZstdCodec::new()?;
            t = parallel::track_parallel(
                &mut sink,
                source,
                z_dec,
                &opt,
                None::<fn(u32, &[sub_windsplat_core::TrackPoint])>,
            )?;
        } else {
            t = track(f, &in_path, &opt)?;
        }
        Ok(())
    })?;

    println!(
        "{} links, {} continuations past two drawings, {} longest track\n{} input bytes, {} with contexts, {} with retiling, {} with fresh pairs, {} with persistent tracks",
        t.links, t.continued, t.longest, t.input, t.control, t.unlinked, t.pairwise, t.output
    );
    Ok(())
}

fn cmd_tree(args: &[String]) -> Result<()> {
    if args.len() < 4 {
        return Err(err("Expected input and a new output path"));
    }
    let in_path = PathBuf::from(&args[2]);
    let out_path = PathBuf::from(&args[3]);
    let mut opt = TreeOptions::default();
    let mut parallel_mode = false;
    let mut i = 4usize;
    while i < args.len() {
        match args[i].as_str() {
            "--tight" => opt.tight = true,
            "--parallel" => parallel_mode = true,
            "--level" if i + 1 < args.len() => {
                i += 1;
                opt.level = parse_u32(&args[i])? as i32;
            }
            flag => return Err(err(format!("Bad tree option {flag}"))),
        }
        i += 1;
    }

    let mut s = TreeStats::default();
    output_file(&out_path, |f| {
        if parallel_mode {
            let mut sink = WriteSeekSink(f);
            let source = FileSource::open(&in_path)?;
            let z_dec = ZstdCodec::new()?;
            s = parallel::tree_parallel(&mut sink, source, z_dec, &opt)?;
        } else {
            s = tree(f, &in_path, &opt)?;
        }
        Ok(())
    })?;

    println!(
        "{} input, {} spatial, {} temporal, {} final bytes\n{} tree packets of {} tested, {} key trees used, {} detail packets\n{} split and {} merge candidates, {} duplicate sites",
        s.input,
        s.spatial,
        s.temporal,
        s.output,
        s.trees,
        s.tested,
        s.referenced,
        s.detail,
        s.splits,
        s.merges,
        s.duplicates
    );
    Ok(())
}

fn cmd_accelerate(args: &[String]) -> Result<()> {
    if args.len() < 4 {
        return Err(err("Expected input and a new output path"));
    }
    let in_path = PathBuf::from(&args[2]);
    let out_path = PathBuf::from(&args[3]);
    let mut opt = TreeOptions::default();
    let mut no_growth = false;
    let mut parallel_mode = false;
    let mut i = 4usize;
    while i < args.len() {
        match args[i].as_str() {
            "--tight" => opt.tight = true,
            "--no-growth" => no_growth = true,
            "--parallel" => parallel_mode = true,
            "--level" if i + 1 < args.len() => {
                i += 1;
                opt.level = parse_u32(&args[i])? as i32;
            }
            flag => return Err(err(format!("Bad accelerate option {flag}"))),
        }
        i += 1;
    }

    let mut s = FastStats::default();
    output_file(&out_path, |f| {
        if parallel_mode {
            let mut sink = WriteSeekSink(f);
            let source = FileSource::open(&in_path)?;
            let z_dec = ZstdCodec::new()?;
            s = parallel::accelerate_parallel(&mut sink, source, z_dec, &opt)?;
        } else {
            s = accelerate(f, &in_path, &opt)?;
        }
        if no_growth && s.output > s.input {
            return Err(err(format!(
                "Accelerated stream would grow by {} bytes. Keep the WSP5 stream or try --tight.",
                s.output - s.input
            )));
        }
        Ok(())
    })?;

    println!(
        "{} input, {} final bytes, {} fast packets of {} tested",
        s.input, s.output, s.accelerated, s.tested
    );
    Ok(())
}

fn run_bench<D: FrameDecoder>(d: &mut Decoder<FileSource, D>) -> Result<()> {
    let n = d.index().len();
    let mut ids: Vec<usize> = (0..n).collect();
    for pass in 0..2 {
        let mut ms = Vec::with_capacity(n * 3);
        let mut state = 7u64;
        let mut next_u64 = || -> u64 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };
        for _ in 0..3 {
            if pass == 1 {
                for i in (1..ids.len()).rev() {
                    let j = (next_u64() % (i + 1) as u64) as usize;
                    ids.swap(i, j);
                }
            }
            for &i in &ids {
                let t = Instant::now();
                d.decode(i)?;
                ms.push(t.elapsed().as_secs_f64() * 1000.0);
            }
        }
        ms.sort_by(|a, b| a.total_cmp(b));
        println!(
            "{} ms per drawing, median {:.3} p95 {:.3} max {:.3}",
            if pass == 1 { "shuffled" } else { "sequential" },
            ms[ms.len() / 2],
            ms[ms.len() * 95 / 100],
            ms[ms.len() - 1]
        );
        if pass == 0 {
            let elapsed: f64 = ms.iter().sum::<f64>() / 3.0;
            if elapsed > 0.0 {
                println!(
                    "{:.3} ms per sequential pass, {:.2}x timeline speed (decode only, includes holds in timeline)",
                    elapsed,
                    1000.0 * duration_seconds(d) / elapsed
                );
            }
        }
    }
    Ok(())
}

fn run_info<D: FrameDecoder>(d: &Decoder<FileSource, D>, path: &str) -> Result<()> {
    let ix = d.index();
    let o = d.options();
    let mut bytes = 0u64;
    let mut keys = 0u32;
    let mut spatial = 0u32;
    let mut fast = 0u32;
    let mut largest = 0u32;
    for (i, e) in ix.iter().enumerate() {
        bytes += u64::from(o.stride) * u64::from(e.count);
        keys += u32::from(e.key as usize == i);
        spatial += u32::from(e.spatial);
        fast += u32::from((e.coding & 32) != 0);
        largest = largest.max(e.count);
    }
    let file_size = fs::metadata(path)?.len();
    let dur = duration_seconds(d);
    println!(
        "WSP{} | {} drawings, {} keys, {} registered | ticks [{}, {}) at {}/{} fps\nstride {}, grid {} x {}, group {}, raw {} bytes, stream {} bytes\n{:.3} seconds, {:.2} MB/min at this mix, largest page {} bytes, {} interleaved tree packets",
        d.version(),
        ix.len(),
        keys,
        spatial,
        ix.first().unwrap().timing.frame,
        ix.last().unwrap().timing.frame + ix.last().unwrap().timing.hold,
        o.fps_num,
        o.fps_den,
        o.stride,
        o.width,
        o.height,
        o.group,
        bytes,
        file_size,
        dur,
        (file_size as f64) * 60.0 / (1e6 * dur),
        u64::from(largest) * u64::from(o.stride),
        fast
    );
    Ok(())
}

fn run_verify<D: FrameDecoder>(d: &mut Decoder<FileSource, D>) -> Result<()> {
    let n = d.index().len();
    for i in 0..n {
        d.decode(i)?;
    }
    println!("Verified {n} drawings and their checksums");
    Ok(())
}

fn run_unpack<D: FrameDecoder>(d: &mut Decoder<FileSource, D>, dir: &Path) -> Result<()> {
    fs::create_dir(dir).map_err(|_| err("Use a new output directory"))?;
    let mut timeline = File::create(dir.join("timeline.tsv"))?;
    let n = d.index().len();
    let stride = d.options().stride;
    for i in 0..n {
        let name = format!(
            "{:07}{}",
            i,
            if stride == 32 { ".splat" } else { ".raw" }
        );
        let data = d.decode(i)?;
        save_file(&dir.join(&name), data)?;
        let e = d.index()[i];
        write!(
            timeline,
            "{}\t{}\t{}",
            e.timing.frame,
            e.timing.hold,
            u8::from(i == e.key as usize)
        )?;
        for f in e.timing.lens {
            write!(timeline, "\t{f}")?;
        }
        writeln!(timeline, "\t{name}")?;
    }
    timeline.flush()?;
    Ok(())
}

fn cmd_compare(args: &[String]) -> Result<()> {
    if args.len() < 4 || args.len() > 6 {
        return Err(err("Usage: sub-windsplat compare FILE.wsp LEVEL [--whole] [--temporal]"));
    }
    let path = PathBuf::from(&args[2]);
    let level: i32 = args[3]
        .parse()
        .map_err(|_| err("Supply a supported positive Zstandard level"))?;
    if level < 1 || level > zstd_safe::max_c_level() {
        return Err(err("Supply a supported positive Zstandard level"));
    }
    let mut whole = false;
    let mut temporal = false;
    for flag in &args[4..] {
        match flag.as_str() {
            "--whole" if !whole => whole = true,
            "--temporal" if !temporal => temporal = true,
            _ => return Err(err("Usage: sub-windsplat compare FILE.wsp LEVEL [--whole] [--temporal]")),
        }
    }

    let mut decoder = Decoder::open(&path)?;
    let stride = decoder.options().stride as usize;
    let n = decoder.index().len();
    let raw: u64 = decoder
        .index()
        .iter()
        .map(|e| u64::from(e.count) * stride as u64)
        .sum();
    if whole && raw > 256 * 1024 * 1024 {
        return Err(err(
            "Over 256 MiB of records. Omit --whole for bounded memory.",
        ));
    }
    let wsp_bytes = fs::metadata(&path)?.len();
    println!(
        "WSP{}   {} drawings   stride {}   Zstd {}   level {}\nraw_bytes {}\nwsp_bytes {}",
        decoder.version(),
        n,
        stride,
        ZstdCodec::version_string(),
        level,
        raw,
        wsp_bytes
    );

    let mut cctx = zstd_safe::CCtx::create();
    let mut dctx = zstd_safe::DCtx::create();
    let mut compressed = Vec::new();
    let mut restored = Vec::new();

    let mut round_trip = |bytes: &[u8]| -> Result<(u64, Vec<u8>)> {
        let bound = zstd_safe::compress_bound(bytes.len());
        if compressed.len() < bound {
            compressed.resize(bound, 0);
        }
        let cn = cctx
            .compress(&mut compressed[..bound], bytes, level)
            .map_err(|_| err("Zstd compress failed"))?;
        restored.resize(bytes.len(), 0);
        let dn = dctx
            .decompress(&mut restored, &compressed[..cn])
            .map_err(|_| err("Zstd decompress failed"))?;
        if dn != bytes.len() || restored != bytes {
            return Err(err("Zstd round trip failed"));
        }
        Ok((cn as u64, restored.clone()))
    };

    let shuffle = |src: &[u8], diff: bool| -> Vec<u8> {
        let mut dst = vec![0u8; src.len()];
        let count = src.len() / stride;
        for b in 0..stride {
            let mut prev = 0u8;
            for j in 0..count {
                let x = src[j * stride + b];
                dst[b * count + j] = x.wrapping_sub(prev);
                if diff {
                    prev = x;
                }
            }
        }
        dst
    };

    let verify_unshuffle = |data: &[u8], diff: bool, src: &[u8]| -> Result<()> {
        let count = src.len() / stride;
        for b in 0..stride {
            let mut prev = 0u8;
            for j in 0..count {
                let x = data[b * count + j].wrapping_add(prev);
                if src[j * stride + b] != x {
                    return Err(err("Shuffle round trip failed"));
                }
                if diff {
                    prev = x;
                }
            }
        }
        Ok(())
    };

    let mut independent = [0u64; 3];
    let mut joined = if whole {
        Vec::with_capacity(raw as usize)
    } else {
        Vec::new()
    };
    let mut anchor = Vec::new();
    let mut key_idx = 0usize;
    let mut t_totals = [0u64; 2];
    let mut t_best = 0u64;
    let mut t_indep = 0u64;
    let mut t_deltas = 0u32;
    let mut t_selected = 0u32;

    for i in 0..n {
        let src = decoder.decode(i)?.to_vec();
        let ref_key = decoder.index()[i].key as usize;
        let mut direct = [0u64; 3];
        direct[0] = round_trip(&src)?.0;
        for (k, slot) in direct.iter_mut().enumerate().skip(1) {
            let sh = shuffle(&src, k == 2);
            let (cost, dec) = round_trip(&sh)?;
            verify_unshuffle(&dec, k == 2, &src)?;
            *slot = cost;
        }
        for k in 0..3 {
            independent[k] += direct[k];
        }
        if temporal {
            let plain = direct[0].min(direct[1]).min(direct[2]);
            t_indep += plain;
            if ref_key == i {
                key_idx = i;
                anchor = src.clone();
                t_totals[0] += direct[1];
                t_totals[1] += direct[1];
                t_best += plain;
            } else {
                if key_idx != ref_key || anchor.is_empty() {
                    return Err(err("Unexpected temporal reference"));
                }
                t_deltas += 1;
                let mut winner = plain;
                let shared = src.len().min(anchor.len());
                let count = src.len() / stride;
                for (mode, tot) in t_totals.iter_mut().enumerate() {
                    let mut res = src.clone();
                    for j in 0..shared {
                        res[j] = if mode == 1 {
                            src[j] ^ anchor[j]
                        } else {
                            src[j].wrapping_sub(anchor[j])
                        };
                    }
                    let (cost, dec) = round_trip(&shuffle(&res, false))?;
                    for j in 0..src.len() {
                        let v = dec[(j % stride) * count + (j / stride)];
                        let base = if j < shared { anchor[j] } else { 0 };
                        let exact = if mode == 1 {
                            v ^ base
                        } else {
                            v.wrapping_add(base)
                        };
                        if exact != src[j] {
                            return Err(err("Temporal round trip failed"));
                        }
                    }
                    *tot += cost;
                    winner = winner.min(cost);
                }
                if winner < plain {
                    t_selected += 1;
                }
                t_best += winner;
            }
        }
        if whole {
            joined.extend_from_slice(&src);
        }
    }

    let names = ["zstd", "shuffle_zstd", "delta_shuffle_zstd"];
    for k in 0..3 {
        println!("{}_per_drawing {}", names[k], independent[k]);
    }
    if whole {
        let mut contiguous = [0u64; 3];
        contiguous[0] = round_trip(&joined)?.0;
        for (k, slot) in contiguous.iter_mut().enumerate().skip(1) {
            let (cost, dec) = round_trip(&shuffle(&joined, k == 2))?;
            verify_unshuffle(&dec, k == 2, &joined)?;
            *slot = cost;
        }
        for k in 0..3 {
            println!("{}_whole {}", names[k], contiguous[k]);
        }
    }
    if temporal {
        println!(
            "key_delta_shuffle_zstd {}\nkey_xor_shuffle_zstd {}\nbest_independent_per_drawing {}\nbest_including_key_per_drawing {}\npreferred_key {} of {} deltas",
            t_totals[0], t_totals[1], t_indep, t_best, t_selected, t_deltas
        );
    }
    println!("All baseline transforms round-tripped exactly.");
    Ok(())
}

fn strip_decoder_flag(args: &[String]) -> Result<(bool, Vec<String>)> {
    let mut use_ruzstd = false;
    let mut rest = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--decoder" {
            if i + 1 >= args.len() {
                return Err(err("Missing --decoder value (zstd|ruzstd)"));
            }
            match args[i + 1].as_str() {
                "zstd" => use_ruzstd = false,
                "ruzstd" => use_ruzstd = true,
                other => return Err(err(format!("Unknown decoder: {other}"))),
            }
            i += 2;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }
    Ok((use_ruzstd, rest))
}

fn run() -> Result<()> {
    let raw_args: Vec<String> = std::env::args().collect();
    if raw_args.len() == 1 || raw_args[1] == "--help" || raw_args[1] == "-h" {
        print!("{HELP}");
        return Ok(());
    }
    if raw_args.len() < 3 {
        return Err(err("Use sub-windsplat --help"));
    }

    match raw_args[1].as_str() {
        "pack" => return cmd_pack(&raw_args),
        "track" => return cmd_track(&raw_args),
        "tree" => return cmd_tree(&raw_args),
        "accelerate" => return cmd_accelerate(&raw_args),
        "compare" => return cmd_compare(&raw_args),
        _ => {}
    }

    let (use_ruzstd, args) = strip_decoder_flag(&raw_args)?;
    if args.len() < 2 {
        return Err(err("Use sub-windsplat --help"));
    }
    let cmd = args[1].as_str();

    if cmd == "extract" && args.len() == 5 {
        let tick = parse_u32(&args[3])?;
        let out_path = Path::new(&args[4]);
        if use_ruzstd {
            let mut d = Decoder::open_ruzstd(&args[2])?;
            let idx = d.find(tick)?;
            save_file(out_path, d.decode(idx)?)?;
        } else {
            let mut d = Decoder::open(&args[2])?;
            let idx = d.find(tick)?;
            save_file(out_path, d.decode(idx)?)?;
        }
        return Ok(());
    }

    if cmd == "unpack" && args.len() == 4 {
        let dir = Path::new(&args[3]);
        if use_ruzstd {
            let mut d = Decoder::open_ruzstd(&args[2])?;
            run_unpack(&mut d, dir)?;
        } else {
            let mut d = Decoder::open(&args[2])?;
            run_unpack(&mut d, dir)?;
        }
        return Ok(());
    }

    if args.len() != 3 {
        return Err(err("Check arguments with sub-windsplat --help"));
    }

    match cmd {
        "info" => {
            if use_ruzstd {
                let d = Decoder::open_ruzstd(&args[2])?;
                run_info(&d, &args[2])
            } else {
                let d = Decoder::open(&args[2])?;
                run_info(&d, &args[2])
            }
        }
        "verify" => {
            if use_ruzstd {
                let mut d = Decoder::open_ruzstd(&args[2])?;
                run_verify(&mut d)
            } else {
                let mut d = Decoder::open(&args[2])?;
                run_verify(&mut d)
            }
        }
        "bench" => {
            if use_ruzstd {
                let mut d = Decoder::open_ruzstd(&args[2])?;
                run_bench(&mut d)
            } else {
                let mut d = Decoder::open(&args[2])?;
                run_bench(&mut d)
            }
        }
        _ => Err(err("Use sub-windsplat --help")),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("sub-windsplat: {e}");
        std::process::exit(1);
    }
}
