//! Joining independent groups keeps the shared field once and preserves every
//! packet byte. A worker never has to decode another worker's output.
use super::{finish, Decoder};
use crate::{
    checksum,
    error::{check, Error, Result},
    wire::validate_timing,
    Entry, ENTRY_SIZE, HEADER_SIZE, MAX_DRAWINGS,
};
use alloc::{borrow::Cow, vec::Vec};

/// Assemble SplatReel clips in timeline order, for example after parallel calls to
/// [`super::encode_with_field`]. All clips must use the same options and field.
/// Validates directories and packet checksums. Reconstruction CRCs are still
/// checked at playback, exactly as for an ordinary clip.
pub fn join(parts: &[Vec<u8>]) -> Result<Vec<u8>> {
    const TOO_LARGE: Error = Error::Invalid("SplatReel combined stream too large");
    check(parts.len() <= MAX_DRAWINGS as usize, "SplatReel part count")?;
    let mut shared = None;
    let mut toc: Vec<Entry> = Vec::new();
    let mut payloads = Vec::with_capacity(parts.len());
    let mut bytes = 0usize;
    for part in parts {
        check(part.starts_with(super::MAGIC), "SplatReel part version")?;
        let decoder = Decoder::open(Cow::Borrowed(part), shared.as_ref())?;
        let index = decoder.index();
        let first = index[0].offset as usize;
        validate_timing(&index[0].timing, toc.last())?;
        check(
            toc.len() + index.len() <= MAX_DRAWINGS as usize,
            "SplatReel drawing count",
        )?;
        let base = toc.len() as u32;
        for mut entry in index.iter().copied() {
            let start = entry.offset as usize;
            check(
                checksum(&part[start..start + entry.bytes as usize]) == entry.packet_crc,
                "SplatReel packet checksum",
            )?;
            entry.key += base;
            entry.offset = bytes as u64;
            bytes = bytes.checked_add(entry.bytes as usize).ok_or(TOO_LARGE)?;
            toc.push(entry);
        }
        payloads.push(&part[first..]);
        shared.get_or_insert(decoder);
    }

    let first = shared.ok_or(Error::Invalid("SplatReel part count"))?;
    let field =
        &first.data[HEADER_SIZE + first.toc.len() * ENTRY_SIZE..first.toc[0].offset as usize];
    let rows = HEADER_SIZE + ENTRY_SIZE * toc.len();
    let start = rows + field.len();
    let total = start.checked_add(bytes).ok_or(TOO_LARGE)?;
    let mut data = Vec::new();
    data.try_reserve_exact(total).map_err(|_| TOO_LARGE)?;
    data.resize(rows, 0);
    data.extend_from_slice(field);
    for entry in &mut toc {
        entry.offset += start as u64;
    }
    for payload in payloads {
        data.extend_from_slice(payload);
    }
    finish(first.options(), &toc, field.len(), &mut data);
    Ok(data)
}
