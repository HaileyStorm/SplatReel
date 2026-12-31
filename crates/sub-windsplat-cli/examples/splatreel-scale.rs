//! Reproducible, in-memory CPU scaling and acceptance run. See bench/README.md.
use std::{env, fs, hint::black_box, path::Path, time::Instant};
use sub_windsplat_core::{reel, Decoder, Drawing, Error, Options, Result};

fn input(source: &[u8]) -> Result<(Options, Vec<Drawing>)> {
    // Both readers expose the same index and borrowed record interface.
    macro_rules! read {
        ($open:expr) => {{
            let mut reader = $open?;
            let mut draws = Vec::with_capacity(reader.index().len());
            for i in 0..reader.index().len() {
                let e = reader.index()[i];
                draws.push(Drawing {
                    timing: e.timing,
                    cut: e.key as usize == i,
                    records: reader.decode(i)?.to_vec(),
                });
            }
            Ok((reader.options().clone(), draws))
        }};
    }
    if source.starts_with(reel::MAGIC) {
        read!(reel::Decoder::new(source))
    } else {
        read!(Decoder::from_slice_zstd(source))
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let usage =
        "splatreel-scale PASSES THREADS[,THREADS...] [--ordered|--human|--best] INPUT.wsp|INPUT.sreel ...";
    let passes: usize = args.next().ok_or(usage)?.parse()?;
    let threads: Vec<usize> = args
        .next()
        .ok_or(usage)?
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<_, _>>()?;
    let mut args = args.peekable();
    type Encode = fn(&Options, &[Drawing]) -> Result<Vec<u8>>;
    let (serial_encode, parallel_encode): (Encode, Encode) = match args.peek().map(String::as_str) {
        Some("--best") => {
            args.next();
            (reel::encode_best, reel::encode_best_parallel)
        }
        Some("--ordered") => {
            args.next();
            (reel::encode_ordered, reel::encode_ordered_parallel)
        }
        Some("--human") => {
            args.next();
            (reel::encode_human, reel::encode_human_parallel)
        }
        _ => (reel::encode, reel::encode_parallel),
    };
    if passes == 0 || args.peek().is_none() || threads.contains(&0) {
        return Err(usage.into());
    }
    println!("id,drawings,raw_bytes,reel_bytes,threads,passes,encode_ms,decode_ms,shuffled_ms");
    for path in args {
        let source = fs::read(&path)?;
        let (o, drawings) = input(&source)?;
        let serial = serial_encode(&o, &drawings)?;
        let raw: usize = drawings.iter().map(|d| d.records.len()).sum();
        let name = Path::new(&path).file_stem().ok_or(usage)?.to_string_lossy();
        let count = drawings.len();
        let mut order: Vec<_> = (0..count).collect();
        let mut rng = 0x1551_cafe_u32;
        for i in (1..count).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            order.swap(i, rng as usize % (i + 1));
        }

        let mut reader = reel::Decoder::new(&serial)?;
        let opt = reader.options();
        assert_eq!(
            (
                opt.stride,
                opt.width,
                opt.height,
                opt.fps_num,
                opt.fps_den,
                opt.group
            ),
            (o.stride, o.width, o.height, o.fps_num, o.fps_den, o.group)
        );
        assert_eq!(reader.index().len(), count);
        for &i in &order {
            let e = reader.index()[i];
            let d = &drawings[i];
            assert_eq!(
                (
                    e.timing.frame,
                    e.timing.hold,
                    e.timing.lens.map(f32::to_bits)
                ),
                (
                    d.timing.frame,
                    d.timing.hold,
                    d.timing.lens.map(f32::to_bits)
                )
            );
            assert!(!d.cut || e.key as usize == i);
            assert_eq!(reader.find(d.timing.frame)?, i);
            assert_eq!(reader.find(d.timing.frame + d.timing.hold - 1)?, i);
            assert!(reader.decode(i)? == d.records);
        }
        for &workers in &threads {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()?;
            let (enc, dec, shuffle) = pool.install(|| -> Result<_> {
                let encode = || {
                    if workers == 1 {
                        serial_encode(&o, &drawings)
                    } else {
                        parallel_encode(&o, &drawings)
                    }
                };
                let decode = |check: bool| -> Result<()> {
                    let mut d = reel::Decoder::new(&serial)?;
                    if workers == 1 {
                        for i in 0..count {
                            black_box(d.decode(i)?);
                        }
                    } else {
                        d.visit_parallel(0..count, |i, bytes| {
                            if check && bytes != drawings[i].records {
                                return Err(Error::Invalid("Parallel decode mismatch"));
                            }
                            black_box(bytes);
                            Ok(())
                        })?;
                    }
                    Ok(())
                };
                // Warm the pool and compare output outside the timed passes.
                assert!(encode()? == serial);
                decode(true)?;
                let enc = median(passes, encode)?;
                let dec = median(passes, || decode(false))?;
                let shuffle = if workers == 1 {
                    let ms = median(passes, || {
                        let mut d = reel::Decoder::new(&serial)?;
                        for &i in &order {
                            black_box(d.decode(i)?);
                        }
                        Ok(())
                    })?;
                    format!("{ms:.6}")
                } else {
                    String::new()
                };
                Ok((enc, dec, shuffle))
            })?;
            println!(
                "{name},{count},{raw},{},{workers},{passes},{enc:.6},{dec:.6},{shuffle}",
                serial.len()
            );
        }
    }
    Ok(())
}

fn median<T>(passes: usize, mut action: impl FnMut() -> Result<T>) -> Result<f64> {
    let mut times = Vec::with_capacity(passes);
    for _ in 0..passes {
        let t = Instant::now();
        let output = action()?;
        times.push(t.elapsed());
        black_box(output);
    }
    times.sort_unstable();
    Ok((times[(passes - 1) / 2] + times[passes / 2]).as_secs_f64() * 500.)
}
