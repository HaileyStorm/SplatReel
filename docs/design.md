# How SplatReel predicts a drawing

A fitted splat often records a construction rule. A rectangular footprint
suggests a subdivision level; slopes help predict depth; a skinning rig can
move several positions in a group. SplatReel stores a compact description of
the rule and the exact residuals. No original mesh, training data, out-of-band
dictionary or artist-specific preset is needed at playback.

[Wire format](format.md) · [Measured performance](../bench/README.md) ·
[WSP architecture](architecture.md)

## From frames to records

The model-free fitter covers the frame with cells from 1 to 8 pixels wide.
It subdivides where colors or opacity change and near guided details. A
reference can guide cell sizes, and a timed set of references can change
with the shot. A [grayscale mask](guides.md) can also protect an object
without changing its colors or transparency. With depth maps, cells split
across depth discontinuities and their centers and scales are back-projected
into the camera. The optional portrait fitter estimates one visible head
surface. Both use the current frame's colors. Tracking follows the last
good fit and can lock neutral shape at a reference frame. An optional
[two-pass fit](gnm-native.md#fitting-a-whole-shot) uses the average
neutral shape over a continuous head track. When the 3D estimate fails,
the fitter can reproject that shape onto the current landmarks and test
the alignment. These fits do not jointly reconstruct all objects from
every view of a scene.

For a textured portrait or a depth-guided scene, projecting a splat center
into the camera often recovers a half-pixel cell. The encoder tries
integer millimetres first, then a binary grid with small corrections.
It reconstructs the center and scales and checks all six float bit
patterns. When the cells follow tile order, `--best` can encode depth
separately and use the registered drawing codec for layout and color.
Other inputs retain their own geometry and order.

## Picking a predictor

In the default profile the encoder checks layout and estimates costs on
small samples. It recognizes projected cells automatically. The ordered
profile only compares byte predictors. The human profile adds a coherent
pose fit and tries stronger compression. With
`--best`, the encoder measures the candidate payloads. Unchanged ends of
a drawing and changes in which bytes vary between records or across time
suggest up to four contiguous regions. The encoder can use a different
prediction in each region. It keeps the original record order and charges
all region headers, the shared field and any extra keys before choosing
the smaller file. The [stream format](format.md) describes the inverse.

## Registered drawings

**Dyadic cells.** For side length s in {1,2,4,8}, an aligned center has
x = 16u + 8s and y = 16v + 8s. In a disjoint 2×2 square there are only
17 outcomes: one parent or one of the 16 subsets of four children.
The quadtree becomes a short grammar per 8×8 tile. The encoder checks
alignment, coverage, shape and tie order, and identifies the auxiliary
layer by the registered convention. If these invariants fail it can encode
opaque bytes. No permutation is silently discarded.

**A gradient is a second measurement.** Approximate the depth step by
integrating the two endpoint slopes with the trapezoid rule. It is exact
for linear slopes before quantization. For a one-sided field use an
estimated derivative gain and, on aligned four-corner neighborhoods,
the mixed difference. Depth and derivative errors are coded separately
from the two-dimensional footprint. A frontier stores only the latest
value crossing each row or column. Besides avoiding a full scatter map,
it lets the decoder use an exact left chroma partner even when brightness
has jumped.

**Overlays.** The encoder infers which opacity values imply an overlay or
sends an explicit presence map, selects a pigment gain, and codes the
remaining differences. No fixed palette or artist-specific opacity range
is assumed.

## Shared fields

Consider a set of observed tuples D(x,y) ordered lexicographically by depth
and two slopes. Let R(x) be the minimum over y, C(y) the minimum over x.
Both bound every observed D from below. Therefore max(R(x), C(y)) is the
**greatest pointwise lower predictor of that separable form**: for any
max(r(x),c(y)) ≤ D on the observations, r ≤ R and c ≤ C. This elementary
order argument works with missing cells, needs no optimization loop and
costs two loads and a max to invert. It connects [mathematical morphology
and tropical methods](https://robotics.ntua.gr/wp-content/uploads/sites/2/2019_Maragos_TropicalGeometry-MM-WeightedLattices_ISMM-1.pdf)
to graphical depth coding. A 32-bit XOR exception preserves a tuple on a
curved surface or at an intersection. The rank-one analogy does not imply
a globally optimal compressed length.

A scene can change color and
subdivision continuously but keep a stable depth field at a coordinate.
The directory can carry one Zstd-compressed field, separated by center
parity. The model uses the last observation at a site; it does not require
the last drawing to be decoded. An encoder probe charges for the field and
rejects sparse agreement. Individual drawings can still ignore it. Repeated
geometry then needs only a flag, or compressed XOR exceptions. A different
path hashes runs of geometry to an independent anchor and separates sparse
paint changes. Hash equality only proposes a candidate: bytes decide.

When one of these fields supplies all the geometry, the color predictor
can forget the coordinates and slopes of its neighbors. Each frontier
slot holds only three color bytes. Green residuals use the footprint
size as a statistical context. The other lanes exploit local brightness,
chroma phase and opacity. Alpha travels with the compressed metadata so
the decoder reconstructs only three entropy-coded channels.

For a small, non-flat drawing, coding both slope corrections directly
avoids one branch per point and keeps each derivative in its own byte
plane. The extended layout is explicit in the packet. A tile expands by
translating precomputed local shape templates, followed by stable depth
scatter to restore painter order.

## Skinned surfaces

If both radii agree, a single scalar can often predict thickness to within
a few representable steps. The encoder checks a sample for variation and
takes the median of 17 ratios. It then checks **every record** for matching
radius bits and an exact signed one-byte correction. If any one fails it
tries another representation. Low mantissa bytes bypass compression;
a zero-padded set of high-byte and material columns lets the existing
vectorized WSP inverse transpose and add the key in one operation.

For less regular patches SplatReel uses a device from reduced-order PDE
solvers: [empirical interpolation at magic points](https://www.mit.edu/~cuongng/publication/pub4/pub4.pdf).
Discover a period and phase from material boundaries. Treat coordinate
vectors as rows of a matrix. Start with a constant basis, pivot at the
largest remaining normalized error, eliminate its row component, and update
all interpolation weights. Each group transmits actual pivot positions.
A small common matrix then predicts all other coordinates. The stored
basis is learned from the current drawing, never the asset filename or an
installed rig. This targets repeated surface sampling, not arbitrary
independent clouds.

When a stable ordinal survives animation, another route fits local
displacements from centered XYZ, a bias and ordinal drift. Regularizing
the *displacement* leaves unobserved directions near identity on a flat
mesh. A block may reuse the last model or use no movement. The decoder
performs no solve. And for an independently sorted scan,
[one common exporter](https://github.com/antimatter15/splat/blob/main/convert.py)
sorts by the product of scales and opacity. A local representative of that
product estimates the missing third scale. Quaternion norm similarly
predicts one byte. Both leave exact remainders.

## Cyclic shapes and rounding cells

A closed cross section sampled at regular phase can have
x = a + b cos θ, y = c + d cos θ, z = e + f sin θ. Rather than matching a
specific count or generator, find mirrored XY neighbors, vote for a period,
and try complete cycles. The Fourier idea has a distant analogue in
[elliptic descriptors for tubular anatomy](https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.14318).
Here the measurement is a string of exact float words.

Ordinary least squares minimizes the wrong thing. A stored normal float q
represents a rounding cell bounded by the midpoints to its adjacent floats.
For t = a + bu that is a strip in (a,b). A miss can be moved toward its
nearest boundary h by adding 1.05(h−t)(1,u)/(1+u²). This is a relaxed
row projection. It is especially useful when many residuals are literally
one representable step away. A single sweep limits encoder work. Midpoint tie rules and
coefficient truncation mean a projection is **not** a proof. Re-evaluate
the actual stored coefficients with the same phase recurrence as the
reader and send exact modular bit corrections. A bad fit simply stays
outside the modeled region.

## Unstructured input

The ordered fallback prices byte filters on contiguous strips spaced
across a drawing, so local repetitions enter the estimate. Only the
selected filter runs on all bytes. A poor estimate can waste space;
it cannot alter the decoded bytes. The literal packet bounds the stored
payload at the input drawing length. Framing and shared data can still
make the complete file larger than its records.

## Related work

These references describe design ideas and alternatives, not directly
comparable compression scores. Methods that quantize input attributes or
judge rendering quality solve a different problem.

| Source | What to borrow or reject |
|---|---|
| [D-FCGS++, 2 Dec 2026](https://arxiv.org/abs/2612.04449) | Stable index motion and separate appearance paths. Exact position displacement alone is insufficient; preserve all attribute bits. |
| [Joint coding of triangle-mesh refinement, 6 Dec 2026](https://arxiv.org/abs/2612.09555) | Treat siblings as one symbol. We use a 17-symbol local grammar without a Transformer. Their exactness is relative to a quantized mesh. |
| [XnYGZip, 8 Dec 2026](https://arxiv.org/abs/2612.12789) and [VAMANA4D, Dec 2026](https://arxiv.org/abs/2612.45341) | Spatial coding and moving coordinate frames can shrink the conditional problem. A tolerance on original points is not our contract. |
| [SPEM, 12 Nov 2026](https://arxiv.org/abs/2611.16212) | Use acquisition structure in the probability model. The rendering analogue is the fitter's lattice and known chroma phase. |
| [ULPack, revised 27 Nov 2026](https://arxiv.org/abs/2610.14184) and [VIREL, revised 26 Oct 2026](https://arxiv.org/abs/2607.22433) | Float bit displacement and exact replay before accepting a lattice. SplatReel differences raw words modulo 2³²; these are not monotone ULP distances across the sign boundary. |
| [NeuralZip, 7 Oct 2026](https://arxiv.org/abs/2610.09916) | Charge model setup to the result. Short drawings skip rANS table building entirely; repeated surfaces can share a field in the directory. |
| [Parquet ALP, 22 Sep 2026](https://parquet.apache.org/blog/2026/09/22/alp-adaptive-lossless-floating-point-encoding-in-apache-parquet/) and [Pco](https://github.com/pcodec/pcodec) | Identify a latent regularity and preserve the remainder. A decimal lattice alone is a poor bet for deformed synthetic geometry. |
| [GSICO](https://github.com/pedrogcmartin/GSICO), [4DGS-compression](https://github.com/X13-A/4DGS-compression), [splats4D](https://github.com/adamraudonis/splats4D/blob/main/docs/FORMAT.md) | Structured maps, separately coded textures and seek indices. A lossless intermediate image codec does not recover a quantized source. |
| [C3](https://github.com/cwida/C3), [fc](https://github.com/xtellect/fc), [gorilla-tsc](https://github.com/Makeph/gorilla-tsc) | Learn inter-column relationships, allow several numerical models, and remember recent differences. Limit the number of candidate trials and long serial bit dependencies. |
| [Jiffy](https://arxiv.org/abs/2209.08196), [meshoptimizer format](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_meshopt_compression/README.md) and [CRAM codecs](https://samtools.github.io/hts-specs/CRAMcodecs.pdf) | Omit invalid samples, use small alphabets, escapes, interleaving and literal bypass. A serial bit decision per possible pixel is an expensive default for sparse art. |
| [LOCO-I](https://pubmed.ncbi.nlm.nih.gov/18262969/), [JPEG XL modular coding](https://cloudinary.com/blog/jpeg-xls-modular-mode-explained) and [Lorenzo prediction](https://digital.library.unt.edu/ark:/67531/metadc1404787/) | A small causal neighborhood often beats a sophisticated search. A mixed difference cancels a locally affine quantity exactly. |
| [3DGSComp tutorial, 5 Dec 2026](https://arxiv.org/abs/2612.09004) and [implementation](https://github.com/hrtavakoli/3DGSComp) | A small example of per-channel static rANS and typed units. Its attribute quantization would not preserve fitted bytes. |
| [GS-NFS, 4 Jun 2026](https://arxiv.org/abs/2606.05650) | Parallel position and attribute coding for dynamic GPU streaming. SplatReel measures native CPU reconstruction. |
