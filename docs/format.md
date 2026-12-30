# FLX2: lossless animation stream

The native Rust implementation is [flux/mod.rs](../crates/sub-windsplat-core/src/flux/mod.rs).
Build with the core's default `zstd` feature. With `rayon`, `encode_parallel`
produces the same file, and `visit_parallel` can deliver a range to independent
renderer slots. The decoder is slice-backed; keep the clip in memory or use
a read-only mapping. It does not fetch byte ranges from a network. The CLI
loads all input drawings before encoding. This format is experimental and
separate from WSP, the static Atlas formats and existing GPU/FFI/Wasm APIs.
The current writer emits FLX2. The reader also opens FLX1 archives. FLX1-only
players must be updated before using files from this writer.

```rust
use sub_windsplat_core::{flux, Drawing, Options, Result};

fn check(o: &Options, drawings: &[Drawing]) -> Result<()> {
    let bytes = flux::encode(o, drawings)?;
    let mut reader = flux::Decoder::new(&bytes)?;
    let i = reader.find(drawings[0].timing.frame)?;
    assert_eq!(reader.decode(i)?, drawings[0].records);
    Ok(())
}
```

## Container

All integers are little-endian. The header and row offsets follow
[wire.rs](../crates/sub-windsplat-core/src/wire.rs). A 40-byte header has
magic `FLX2`, then nine u32 values: drawing count, stride, frame-rate numerator
and denominator, width, height, maximum group length, compressed shared-field
length and CRC-32. Compute the IEEE CRC over the header (checksum zeroed),
all rows and the optional field. Maximums: 1,000,000 drawings, 1,048,576
records/drawing, 4096 per grid dimension, group 64. At least one drawing
and one record per drawing, stride 16 or 32.

Each 64-byte row contains start tick, hold, record count, key index (4 × u32),
packet offset (u64), compressed bytes, original record bytes, original CRC,
packet CRC, reserved zero, packet kind (6 × u32), and four finite f32 lens
values. Timelines are contiguous with positive holds. Every forced cut starts
independently. Other drawings may also be independent. A reference index
must name an earlier self-key within the group limit. It need not be the
nearest independently decodable drawing. No delta ever references a delta.
The index does not distinguish an authored cut from an encoder-selected key;
export marks all independent drawings as cuts. Timeline repacking preserves
content but need not reproduce the same grouping or compressed bytes.

A nonempty shared field is one Zstd frame of two u32 planes of padded
width × height (round up to multiples of 8); odd half-pixel centers precede
integer centers. Each entry packs depth in the high 16 bits then the two
slope bytes. At most 32 MiB inflated. This is a per-stream prediction aid,
counted in size and opening time. After it, drawing packets are contiguous
and finish exactly at EOF. Both compressed and reconstructed checksums are
checked during playback. Checksums detect damage, not deliberate forgery.

## Packet kinds

| ID | Representation | Inverse |
|---:|---|---|
| 0 | Literal | Exactly the raw records. Also the expansion fallback. |
| 1 | Ordered | One Zstd frame: WSP byte and temporal predictor masks, then byte planes; inverse uses the existing SIMD ordered kernel. |
| 2 | Surface | Tile grammar, optional overlays, depth and pigment models. See below. |
| 3 | Harmonic | [wide.rs](../crates/sub-windsplat-core/src/flux/wide.rs): phase step, spans, six high-48-bit binary64 coefficients per span, sparse rounding fixes, zigzag fourth differences elsewhere. Material selector chooses an RGB palette plus runs, changed planes or RGB over gaps. |
| 4 | Scan | [scan.rs](../crates/sub-windsplat-core/src/flux/scan.rs): one f64 volume proxy per 256 records, byte planes with a modular third-scale prediction, color lift and quaternion prediction. Independent only. |
| 5 | Repeat | One zero byte; output equals the anchor. |
| 6 | Runs | [reuse.rs](../crates/sub-windsplat-core/src/flux/reuse.rs): tagged literal, copy, sparse or dense tint spans; 7-bit varints, four edit planes. |
| 7 | Motion | [motion.rs](../crates/sub-windsplat-core/src/flux/motion.rs): 64-record blocks, identity, previous or new f32 affine displacement model, exact residuals, changing material lanes. |
| 8 | Patch | [patch.rs](../crates/sub-windsplat-core/src/flux/patch.rs): repeated groups share an interpolation matrix; exact pivot positions, residual planes and material reconstruction. |
| 9 | Vertex | [vertex.rs](../crates/sub-windsplat-core/src/flux/vertex.rs): literal mantissa bytes and a proportional scale model. 32-byte records only. |

Kinds 3, 4, 6, 7 and 8 each use one Zstd frame. For details such as control
codes and plane order see the linked encoder/decoder pairs. Angular steps
are transmitted, not recomputed by platform trigonometry at decode. Replay
requires ordinary IEEE arithmetic, round-to-nearest and the written operation
order, without fast-math reassociation. A predictor may use rounded
coefficients; its result is **never** substituted for the original word
without its saved correction. Encoder eligibility checks bypass unsuitable
float or layout data. Only the Windows x64 build is measured here.

### Surface packet

[relief.rs](../crates/sub-windsplat-core/src/flux/relief.rs) stores a u32
compressed metadata length, exactly that many bytes in one Zstd frame, then
a concatenation of unwrapped entropy lanes. Metadata starts with a flag byte,
base count and four 4-byte shape tuples. Bits from least significant: overlay,
one-sided gradients and variable angle, short drawing, alternate depth field,
indexed color, global field, global field without exceptions. Bit 7 selects one of two extended layouts
according to the field flag (bit 3). The original FLX1 layout has bit 7 clear.

Read one tag per padded 8×8 tile. 255 is one root; otherwise each pair of bits
describes a quadrant: 0 absent, 1 leaf, 2 four subcells, 3 invalid. A subcell
byte is a four-bit child mask or 16 for a single 2×2 leaf. Traverse quadrants
and children in Morton order. Each center and scale then follows without
coordinate words. Layer membership maps, field data, indexed color data,
optional derivative gain, high depth bytes, lane models or short-lane bytes,
and large slope escapes follow in the order implemented by the inverse.

In the standard layout, two signed slope differences in −7…7 share a byte; 0x88 consumes a literal
pair. Depth uses a zigzag code. Long drawings use
[four interleaved rANS states](../crates/sub-windsplat-core/src/flux/entropy.rs)
per active lane, 4096 slots, 16-bit refills, explicit lane lengths, and
contexts from earlier planes. Constant lanes have no entropy body. A
contour layer is rebuilt from its presence map, selected color lift and
12 correction bytes per overlay before stable depth scatter. The encoder
rejects noncanonical ties, unrepresentable center layouts, overlaps and
unsupported shape variations from this mode; they still have an ordered or
literal representation.

### Extended surface layouts

* **Bit 7 set, bit 3 clear:** requires the short flag. The high depth bytes
  are followed by a full signed Y-slope plane. The short lanes then hold
  X slope, depth low byte, green, red, blue, opacity and angle. No nibble
  packing or slope escapes.
* **Bits 7 and 3 set:** complete geometry with no palette, short flag or
  forward gradients. Instead of depth high bytes, store the opacity residual
  plane in metadata. Only green, red and blue have rANS lanes. Green's four
  models use footprint level; the other channels each use 12 models combining
  phase, opacity and residual magnitude as specified by `colors!` in
  [relief.rs](../crates/sub-windsplat-core/src/flux/relief.rs).

In the second case, the top and left frontiers hold packed green, red and
blue, initially zero. Use their componentwise rounded-up average, or the
other color when either is zero. For the second center in a horizontal pair
with a nonzero left color, predict chroma from the left. Reconstruct green
first, then red and blue relative to it. Update the whole footprint only
after applying all corrections. Black is a valid color; its special treatment
changes prediction only.

### Vertex packet

For n records read 8n literal bytes, then one Zstd frame expanding to
8 + 32n bytes. The literal stream contains two low bytes each of X, Y, Z
and radius, interleaved by record. The frame starts with a positive finite
binary64 multiplier followed by 32 byte planes in record order. Planes
2–3, 6–7, 10–11, 14–15 and 24–31 contain modular differences from the
anchor or from zero. Column 20 holds a signed correction. Other planes
are zero padding for the SIMD transpose. If present, the anchor has n records.

Reassemble the four words, duplicate radius into the second scale and
multiply the binary32 radius by the binary64 multiplier in binary64.
Round to binary32, reinterpret as a u32 and add the sign-extended
correction modulo 2³² to recover the third scale. A record that fails the
equal-radius or correction range checks disqualifies this representation.

### Encoder choices

The writer sets the short flag below 8,192
surface points (excluding overlays). Its metadata Zstd level is 2 below
4,096 points, 5 from 4,096 to 8,191 and 3 above that. A reader must follow
the flags rather than infer the layout from the point count.

For ordered packets of at least 4,096 records, [planes.rs](../crates/sub-windsplat-core/src/flux/planes.rs)
prices byte, first difference, temporal delta and differenced temporal
delta on eight evenly placed 512-record strips. A missing reference byte
counts as zero. Only the winning transform for each byte position runs
over the full input. First differences carry across block boundaries,
and all subtractions wrap modulo 256. The explicit masks still drive the
original inverse. A bad sample can increase size but cannot lose data.

### Runtime boundaries

One decoder caches one independent drawing. It also owns reusable surface
workspace: point storage, planes, a width-sized frontier, counts and entropy
tables. Capacity can reflect the largest drawing decoded so far and is freed
when the decoder is dropped. Returned slices are borrowed;
copy or consume them before the next mutable call. A failed anchor cannot
poison the cache. When the Rayon feature is enabled, range callbacks can
finish out of order; index the destination by drawing number. The worker
pool shares immutable tables, not a mutable decoder. Use bounded prefetch
windows for interactive playback. Stream access, timing, camera bits, and
draw-order checks are independent of whether the image looks plausible.
