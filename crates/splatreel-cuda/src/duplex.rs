//! Overlap independent streams. The CPU job has its own pool so the
//! coordinator thread remains free to submit GPU work and handle playback.
use super::CudaCodec;
use rayon::ThreadPool;
use std::ops::Range;
use sub_windsplat_core::{
    reel::{self, Decoder},
    Drawing, Options, Result,
};

/// Which device encodes. The other decodes a different, existing clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    /// Adaptive CPU encoding alongside CUDA playback of ordered packets.
    CpuEncode,
    /// CUDA ordered encoding alongside parallel CPU playback of any packet type.
    CudaEncode,
}

fn overlap<A: Send, B>(
    pool: &ThreadPool,
    cpu: impl FnOnce() -> Result<A> + Send,
    device: impl FnOnce() -> Result<B>,
) -> Result<(A, B)> {
    let mut output = None;
    let gpu = pool.in_place_scope(|scope| {
        scope.spawn(|_| output = Some(cpu()));
        device()
    });
    // The scope joins even when one operation fails. There is no detached
    // work borrowing the source or writing renderer slots after return.
    Ok((output.expect("joined CPU task")?, gpu?))
}

impl CudaCodec {
    /// Encode fitted drawings while playing a range of an independent clip.
    /// Use a separate CPU pool. CUDA's host stages use the calling Rayon pool.
    /// The visitor may run concurrently and out of order for CPU playback.
    /// If either job fails, some slots may have been filled before the error.
    pub fn duplex(
        &mut self,
        cpu: &ThreadPool,
        mode: Pairing,
        source: (&Options, &[Drawing]),
        reader: &mut Decoder<'_>,
        range: Range<usize>,
        visit: impl Fn(usize, &[u8]) -> Result<()> + Sync,
    ) -> Result<Vec<u8>> {
        let (o, drawings) = source;
        match mode {
            Pairing::CpuEncode => {
                let (file, ()) = overlap(
                    cpu,
                    || reel::encode_parallel(o, drawings),
                    || self.visit(reader, range, visit),
                )?;
                Ok(file)
            }
            Pairing::CudaEncode => {
                let visit = &visit;
                let ((), file) = overlap(
                    cpu,
                    move || reader.visit_parallel(range, visit),
                    || self.encode(o, drawings),
                )?;
                Ok(file)
            }
        }
    }
}
