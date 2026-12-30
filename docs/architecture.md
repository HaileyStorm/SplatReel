# SubWindSplat at 117bc25: where the bytes and work go

This is a source map of the original clone (workspace 0.9.1). Start with the
[CLI dispatcher](../crates/sub-windsplat-cli/src/main.rs), then follow
[the core exports](../crates/sub-windsplat-core/src/lib.rs). There are two
different contracts: **WSP** recovers fitted animated records in their original
draw order; **Atlas** prunes and quantizes static 3D Gaussians. Neither recovers
the video used to fit a splat. Matching a rendered image, a sorted multiset or
even every quantized Atlas plane would not prove lossless WSP recovery.

## One drawing, from file to caller

The [workspace](../Cargo.toml) has five crates. The Rust core uses `no_std` and
`alloc`; [features](../crates/sub-windsplat-core/Cargo.toml) select file support,
native Zstd, pure-Rust ruzstd decoding and Rayon. The two original CLI names
share [one implementation](../crates/sub-windsplat-cli/src/bin/sub-windsplat.rs).
`pack` takes files or a timeline, constructs `Drawing` values, reserves the
directory, writes packets and seeks back to finish the index. The same
[encoder](../crates/sub-windsplat-core/src/encoder.rs) can target a byte vector.
`extract` accepts a timeline tick; `unpack` iterates drawings. Distinguish a
drawing from the number of ticks for which it is displayed.

[wire.rs](../crates/sub-windsplat-core/src/wire.rs) specifies a 40-byte header
and 64 bytes per drawing. The header carries version, count, stride, rational
tick rate, grid and maximum group length. Each row carries start, hold, record
count, key index, offset, compressed and inflated sizes, two checksums,
transform, coding flags and four finite lens floats. Holds must be positive and
contiguous; the first tick need not be zero. The parser checks the directory
CRC, versions and mode combinations, per-transform size bounds, dependency
structure, contiguous offsets and exact file length. Limits include 1,000,000
drawings, 1,048,576 records per drawing, dimensions 1–4096 and groups of 1–64.
Those are individual limits, not a promise of a small combined allocation.

The [decoder](../crates/sub-windsplat-core/src/decoder.rs) binary-searches starts
with `partition_point`. A delta points directly to its group's key, shares its
transform and never needs another delta. **After opening the directory**, a
cold lookup reads at most two packets; a cached key saves one. The decoder
checks the compressed IEEE CRC-32, inflates one frame, inverts the selected
transform, then checks the recovered record CRC-32. SHA-256 comparisons in the
[original README](subwindsplat.md) are external evidence, not the wire checksum.
[Both built-in backends](../crates/sub-windsplat-core/src/codec.rs) require
known, matching content size and enforce a 64 MiB Zstd window limit. This is
not a total-memory limit: the decoder retains packet, inflated payload, key,
working pose, lookup and scratch storage. Rust `decode` returns a borrowed slice.

## How the representation changes

**WSP2, ordered.** [Transform 0](../crates/sub-windsplat-core/src/ordered.rs)
works on arbitrary 16- or 32-byte records. For each byte column it prices raw,
first difference, and, when available, anchor subtraction and the first
difference of that subtraction. It uses level-1 Zstd estimates, then compresses
the selected planes together. For 32-byte records, at least 32 sites and level
≥3, a second trial can finite-difference the first six little-endian words up
to third order, preserving carries across bytes. Nothing interprets those
words as floats. SIMD inverse paths fuse prefix reconstruction and transposition.
An encoder can spend many trial compressions finding a representation that
the decoder reconstructs with a few adds.

**WSP2, spatial.** [Registration](../crates/sub-windsplat-core/src/grid.rs)
reads little-endian `x,y,z:u16`, then bytes `dx,dy,major,minor,angle,thickness,
r,g,b,a`. It subtracts green from red and blue modulo 256. The grid rounds
dimensions up to multiples of eight; five times the padded area must fit the
24-bit address space. A base address combines a raster 8×8 tile, a Morton
pixel index and two scale bits. `major == 12` instead selects a separate raster
ink layer. Registration checks that the address regenerates both coordinates
exactly. [Transform 1](../crates/sub-windsplat-core/src/spatial.rs) codes address
gaps, group and residual planes; it tests slope extrapolation, zigzag folding,
anchor matches and optional 32-pixel block motion.

**Why order usually costs little.** Increment a group whenever original depth
strictly increases. Within each group depth is now non-increasing by
construction. Stable sorting the spatial list by
`(group << 16) | (65535 - z)` therefore restores every strict-order relation.
Only ties remain. The encoder writes pairs of 32-bit destination and spatial
source indices for mismatches. These are replacements, not swaps. More than
eight groups or patch bytes exceeding twice the record count fail registration;
ordered coding remains available. CPU scatter uses counting for spans up to
4096 buckets, otherwise stable 10+9-bit radix passes. A different traversal
can change the tie bill even with identical coordinates and depths.

**WSP3, lattice.** [Layout](../crates/sub-windsplat-core/src/lattice.rs)
turns registered sites into 13 planes: three address bytes, shape rank, alpha,
two zigzag depth bytes, two slopes, angle and three colour residuals. Five
dictionaries each allow 256 distinct `(group,major,minor,thickness)` tuples.
For aligned base scale `k`, a footprint spans `4^k` consecutive Morton pixels.
Subtracting `[0,3,12,48][k]` from `id >> 2` gives its start. The address code is
`4*(start - previous_end) + k`: adjacent footprints need only a scale symbol.
Ink restarts the cursor and codes raster gaps. Invalid layouts can stay spatial.

Depth prediction adds `trunc(3*(Δx*(dx-128)+Δy*(dy-128))/50)` to the
predictor's depth with wrapping arithmetic; coordinates are in sixteenths of
a pixel. Neighbourhood taps mix left/top paint, circular angles and a covering
base site for ink. A motion field can replace or blend paint and substitute
angles or slopes. It does **not** directly copy the entire matched record.
Large drawings can trial a separate paint entropy stream. Ordinary greedy
packing takes a valid delta only if it saves more than 16 bytes against the
key. Optional dynamic programming plans small lattice groups (maximum four)
within bounded windows.

**WSP4, track.** [Tracking](../crates/sub-windsplat-core/src/tracking.rs)
builds temporary trajectories from mutually preferred matches, rejects tied
choices, and projects correspondences into scored 16- or 32-pixel fields.
The decoder needs the chosen vectors and masks, not the matching algorithm.
[Context rANS](../crates/sub-windsplat-core/src/rans.rs) uses four interleaved
states and 12-bit frequency precision for shape, depth low byte, slopes,
angle, green and both chroma residuals, in that order. Previously decoded
lanes select later contexts; the sign of the green residual can reverse
chroma signs. Addresses, alpha and depth high byte bypass this coder, but
the **entire packet** still goes through Zstd.

**WSP5, tree.** [The optimizer](../crates/sub-windsplat-core/src/tree.rs)
competes against the incoming packet. [The forest](../crates/sub-windsplat-core/src/forest.rs)
replaces address planes with four levels of empty, leaf, full-split or
partial-split occupancy, explicit duplicate-leaf decisions and a contour mask.
Disjoint footprints permit this representation; repeated base IDs are distinct
from overlapping unequal footprints. Contexts use neighbours and optionally
motion-shifted key occupancy. An adaptive binary range coder emits the decisions.
The detailed attribute model adds contexts including preceding residuals.
The 41- and 100-model variants serialize 256 two-byte frequencies per model
plus four state words: 21,008 and 51,216 bytes **before** outer compression,
not that much on disk.

**WSP6, accelerate.** [Repacking](../crates/sub-windsplat-core/src/compute.rs)
refines attribute frequencies and substitutes eight interleaved binary rANS
states with 1,136 split frequencies for the range-coded tree. It can keep older
packet forms; the file magic alone does not identify the hot loop. Accelerated
candidates need not beat the original size; the CLI offers `--no-growth`.

## What to optimize and how to compare

The four commands repeatedly reconstruct, price and recompress intermediate
representations. Parallel offline stages batch up to 16 groups / 64 drawings,
reuse per-worker scratch and commit in order. Initial packing also uses a
64 MiB input batching threshold, not a resident-memory ceiling. Decoding avoids
the search but still builds model tables, walks occupancy, reconstructs causal
attributes and scatters records. The forest allocates 85 node bytes per padded
8×8 tile even when empty; a populated decode lookup uses 64 four-byte indices
per tile per active layer. Thin silhouettes and dense fields pay different costs.

The first shortcut to test is whether the fitter already encoded a relation
in another lane. For example, tally exact parent-to-ink matches of depth,
slopes and pigment together, then price one match symbol plus exceptions
against all separate residuals. A fully covered 8×8 base tile needs at most
21 split decisions (1+4+16) before duplicates; repeated patterns can expand
from a lookup table. Neither observation guarantees a gain over conditioned
entropy coding. Count escapes, model descriptions, tie repairs, index and
checksums; require byte comparison after shuffled as well as sequential reads.

The original `bench` times three sequential and three shuffled passes through
an already-open file decoder, reporting drawing percentiles and the mean
sequential pass time. Timeline speed credits holds. Separate opening, I/O,
in-memory encoding, CPU decoding and device-only work. README timing and
parity figures are upstream reports, not fresh measurements or a security audit.

## Interfaces, static assets and evidence

- [C99](../crates/sub-windsplat-ffi/include/sub_windsplat.h) exposes opaque
  handles. [The bridge](../crates/sub-windsplat-ffi/src/lib.rs) copies input,
  catches unwinding panics and reports status and thread-local errors. Callers
  still own pointer validity, exclusive decoder access and output capacity.
  [Wasm](../crates/sub-windsplat-wasm/src/lib.rs) uses wasm-bindgen and ruzstd;
  drawing output is copied to an owned vector. Its unsafe-code prohibition
  applies to that crate, not every dependency.
- [GPU playback](../crates/sub-windsplat-wgpu/src/lib.rs) starts **after** CPU
  entropy and causal pigment/angle work. The feeder emits 24-byte sites and
  8-byte patches. [WGSL](../crates/sub-windsplat-wgpu/src/shaders) scans
  slope/depth dependencies when requested, sorts compact key/index pairs in
  7+7+5 bits and packs 16-byte records with last-wins patch replay. Ring slots
  and anchor tokens support overlap; readback adds a distinct cost.
- [Atlas](../crates/sub-windsplat-core/src/atlas/mod.rs) uses coarse-cell
  competition, spherical rank ordering, quantized position/scale/rotation and
  colour planes, SIMD prediction and raw, Zstd or rANS payloads. WSA1 has a
  72-byte header and CRC-32C. [WSAP](../crates/sub-windsplat-core/src/atlas/progressive.rs)
  carries 1–8 disjoint WSA1 layers, boundary representatives first, capped at
  64 MiB. [GPU batch encoding](../crates/sub-windsplat-wgpu/src/atlas_encode.rs)
  accelerates scoring and key generation; selection and packing still involve
  the CPU. Static retention and quantization ratios cannot benchmark WSP.
- [Core tests](../crates/sub-windsplat-core/tests) exercise generated records,
  seeking, malformed inputs, parallel parity and Atlas.
  [GPU tests](../crates/sub-windsplat-wgpu/tests) distinguish shader validation
  from adapter-dependent execution. [Forgejo CI](../.forgejo/workflows/ci.yml)
  includes feature builds, optional target checks, Clippy, tests, C dynamic
  linking and Atlas smoke/benchmark steps. [Debian packaging](../packaging/build-debs.sh)
  separates CLI, runtime and development files. The [release job](../.forgejo/workflows/release-deb.yml)
  handles tag/version checks, assets and optional publication.

Recent history separates runtime changes from distribution: `f569fcf` added
Atlas SIMD/GPU work, `14d796e` progressive layers and GPU tools, `df0e6b8`
cross-crate fixes, and `2012613` tagged 0.9.1. Then `53a9949` adopted the
source-available [MITNC-1.1 text](../LICENSE), with exclusions and notice
conditions; the [notices](../NOTICE.md) also credit the
MIT WindSplat original. `117bc25` changed release mirroring, not the codec.
