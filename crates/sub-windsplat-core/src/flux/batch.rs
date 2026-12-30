//! Indexed prefetch for a clip or part of one. Work is distributed across
//! independent groups; a callback can fill renderer-owned slots directly.
use super::Decoder;
use crate::{
    error::{check, Result},
    Entry, ZstdCodec,
};
use alloc::{sync::Arc, vec::Vec};
use core::ops::Range;
use rayon::prelude::*;

fn spans(toc: &[Entry], request: Range<usize>) -> Result<Vec<Range<usize>>> {
    check(
        request.start <= request.end && request.end <= toc.len(),
        "Invalid prefetch range",
    )?;
    let mut jobs = Vec::new();
    if request.is_empty() {
        return Ok(jobs);
    }
    let chunk = request.len().div_ceil(rayon::current_num_threads());
    let mut first = request.start;
    for i in request.clone().skip(1) {
        if i - first >= chunk && toc[i].key as usize == i {
            jobs.push(first..i);
            first = i;
        }
    }
    jobs.push(first..request.end);
    Ok(jobs)
}

impl Decoder<'_> {
    /// Decode a range using the current Rayon pool. Calls can arrive out of
    /// order; bytes are borrowed for the callback only. After an error other
    /// jobs may already have filled some slots. Does not disturb the seek cache.
    pub fn visit_parallel(
        &self,
        request: Range<usize>,
        visit: impl Fn(usize, &[u8]) -> Result<()> + Sync,
    ) -> Result<()> {
        let jobs = spans(self.index(), request)?;
        let (data, toc, prior, options) = (self.data, &self.toc, &self.prior, &self.options);
        jobs.into_par_iter().try_for_each(|span| {
            let mut d = Decoder {
                data,
                toc: Arc::clone(toc),
                prior: Arc::clone(prior),
                surface: Default::default(),
                options: options.clone(),
                z: ZstdCodec::new()?,
                cached: None,
                anchor: Vec::new(),
                out: Vec::new(),
            };
            for i in span {
                visit(i, d.decode(i)?)?
            }
            Ok(())
        })
    }
}

/// The same prefetch policy for existing WSP streams. Each job has its
/// own ordinary WSP reader and anchor cache.
pub fn visit_wsp_parallel(
    data: &[u8],
    request: Range<usize>,
    visit: impl Fn(usize, &[u8]) -> Result<()> + Sync,
) -> Result<()> {
    let jobs = spans(crate::Decoder::from_slice_zstd(data)?.index(), request)?;
    jobs.into_par_iter().try_for_each(|span| {
        let mut d = crate::Decoder::from_slice_zstd(data)?;
        for i in span {
            visit(i, d.decode(i)?)?
        }
        Ok(())
    })
}
