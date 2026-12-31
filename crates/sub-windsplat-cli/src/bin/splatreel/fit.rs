//! Local RGBA and optional landmark inputs for single-view fitting.
use super::{fs, reel, wsp, Drawing, Options, Path, Result};
use rayon::prelude::*;
use std::io::ErrorKind;

fn landmarks(path: &Path) -> wsp::Result<Vec<f32>> {
    let file = path.with_extension("glr");
    let len = match fs::metadata(&file) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e.into()),
    };
    if len > 4096 * 12 || len % 12 != 0 {
        return Err(wsp::Error::Message(format!(
            "Invalid landmark triples in {}",
            file.display()
        )));
    }
    Ok(fs::read(file)?
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect())
}

fn focus(path: &Path, pixels: u64) -> wsp::Result<Vec<u8>> {
    let file = path.with_extension("mask");
    match fs::metadata(&file) {
        Ok(m) if m.len() == pixels => Ok(fs::read(file)?),
        Ok(_) => Err(wsp::Error::Message(format!(
            "Wrong mask length for {}",
            file.display()
        ))),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

pub(super) fn read(
    path: &Path,
    options: &Options,
    parallel: bool,
    reference: Option<&Path>,
    portrait: bool,
) -> Result<Vec<Drawing>> {
    let rows = super::timeline(path, options)?;
    let mut guide = None;
    let mut raw = Vec::new();
    if let Some(path) = reference {
        if path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("raw"))
        {
            let size = fs::metadata(path)?.len();
            if size == 0 || size > u64::from(wsp::MAX_RECORDS) * 16 {
                return Err("Expected a nonempty registered reference".into());
            }
            raw = fs::read(path)?;
        } else {
            let d = reel::Decoder::from_vec(fs::read(path)?)?;
            let o = d.options();
            if (o.stride, o.width, o.height) != (16, options.width, options.height)
                || (d.index().len() > 1
                    && u64::from(o.fps_num) * u64::from(options.fps_den)
                        != u64::from(o.fps_den) * u64::from(options.fps_num))
            {
                return Err("Expected a registered guide with matching grid and tick rate".into());
            }
            guide = Some(d);
        }
    }
    let mut first = 0;
    let mut drawings = Vec::with_capacity(rows.len());
    while first < rows.len() {
        // Process one reference hold at a time. Keep only one decoded guide
        // and at most one input image per fitting worker.
        let mut end = rows.len();
        let detail = if let Some(d) = &mut guide {
            let key = if d.index().len() == 1 {
                0
            } else {
                let i = d.find(rows[first].timing.frame)?;
                let t = d.index()[i].timing;
                end = first + rows[first..].partition_point(|r| r.timing.frame < t.frame + t.hold);
                i
            };
            d.decode(key)?
        } else {
            &raw
        };
        let fit = |r: &super::Row| -> wsp::Result<Drawing> {
            let expected = u64::from(options.width) * u64::from(options.height) * 4;
            if fs::metadata(&r.path)?.len() != expected {
                return Err(wsp::Error::Message(format!(
                    "Wrong RGBA length for {}",
                    r.path.display()
                )));
            }
            let rgba = fs::read(&r.path)?;
            let (w, h) = (options.width, options.height);
            let mut lens = r.timing.lens;
            if lens[0] <= 0. || lens[1] <= 0. {
                // Match track.py's default 60-degree diagonal camera
                // without replacing any authored lens bits in the stream.
                let f = ((f64::from(w * w + h * h) * 0.75).sqrt()) as f32;
                lens = [f, f, w as f32 / 2., h as f32 / 2.];
            }
            let records = if portrait {
                let head = r.path.with_extension("splat");
                if fs::metadata(&head)?.len() != 729 * 32 {
                    return Err(wsp::Error::Invalid(
                        "Expected a 729-point head beside each image",
                    ));
                }
                reel::fit_portrait(w, h, &rgba, &fs::read(head)?, lens)?
            } else {
                let guides = reel::FitGuides {
                    landmarks: &landmarks(&r.path)?,
                    reference: detail,
                    focus: &focus(&r.path, expected / 4)?,
                };
                if options.stride == 32 {
                    let file = r.path.with_extension("depth");
                    if fs::metadata(&file)?.len() != expected / 2 {
                        return Err(wsp::Error::Message(format!(
                            "Wrong depth length for {}",
                            file.display()
                        )));
                    }
                    let depth: Vec<_> = fs::read(file)?
                        .chunks_exact(2)
                        .map(|v| u16::from_le_bytes([v[0], v[1]]))
                        .collect();
                    reel::fit_scene(w, h, &rgba, &depth, lens, guides)?
                } else {
                    reel::fit_rgba(w, h, &rgba, guides)?
                }
            };
            Ok(Drawing {
                timing: r.timing,
                cut: r.cut,
                records,
            })
        };
        let part = &rows[first..end];
        if parallel && part.len() > 1 {
            drawings.extend(part.par_iter().map(fit).collect::<wsp::Result<Vec<_>>>()?);
        } else {
            for row in part {
                drawings.push(fit(row)?);
            }
        }
        first = end;
    }
    Ok(drawings)
}
