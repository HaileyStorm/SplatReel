# Why Flux predicts the way things were made

A splat is often a **measurement of a hidden construction**, not 16 or 32 independent numbers. A fitter leaves evidence about subdivision, local derivatives, ordering and color sampling. An animation rig leaves evidence about which points move as a group. Identical words are only the simplest consequence. Two streams can share every geometric rule while sharing almost no literal bytes.

Flux asks which inexpensive construction explains a region, stores enough information to repeat the prediction, and transmits the mismatch. No learned weights, original mesh, source images, publication assets or out-of-band dictionaries are required at playback. This is a synthesis and an experiment, not a priority claim.

[Original repository analysis](architecture.md) · [Packet and API reference](format.md) · [Experiments and evidence](benchmarks.md)

## Session 1 — Where is information actually disappearing?

[WindSplat’s own measurements](https://github.com/waltwildwest/wind-splat/blob/210b182779325397716ea521abb6f076a5ea2064/docs/Measurements.md)
are unusually useful negative evidence. On Showa the grouped WSP6 file saves
152,219 bytes over independent packets; persistence in the tracker contributes
just 9,541 bytes at the reported comparison point. Even a perfect speedup
of that search cannot create a large size advantage. On koi a whole-clip
delta/shuffle control beats WSP2 but loses bounded seek. These are different
problems. Never count pruned, reordered, resampled or merely visually
indistinguishable records as a win.

Three independent source passes looked at registration geometry, recent splat work, and numerical/database coding. We then revisited the most promising ideas under timing and size pressure. Representative leads, including small projects that deserve attention:

| Source | What to borrow or reject |
|---|---|
| [D-FCGS++, 2 Dec 2026](https://arxiv.org/abs/2612.04449) | Stable index motion and separate appearance paths. Exact position displacement alone is insufficient; preserve all attribute bits. |
| [Joint coding of triangle-mesh refinement, 6 Dec 2026](https://arxiv.org/abs/2612.09555) | Treat siblings as one symbol. We use a 17-symbol local grammar without a Transformer. Their exactness is relative to a quantized mesh. |
| [XnYGZip, 8 Dec 2026](https://arxiv.org/abs/2612.12789) and [VAMANA4D, Dec 2026](https://arxiv.org/abs/2612.45341) | Spatial coding and moving coordinate frames can shrink the conditional problem. A tolerance on original points is not our contract. |
| [SPEM, 12 Nov 2026](https://arxiv.org/abs/2611.16212) | Use acquisition structure in the probability model. The rendering analogue is the fitter's lattice and known chroma phase. |
| [ULPack, revised 27 Nov 2026](https://arxiv.org/abs/2610.14184) and [VIREL, revised 26 Oct 2026](https://arxiv.org/abs/2607.22433) | Float bit displacement and exact replay before accepting a lattice. Flux differences raw words modulo 2³²; these are not monotone ULP distances across the sign boundary. |
| [NeuralZip, 7 Oct 2026](https://arxiv.org/abs/2610.09916) | Charge model setup to the result. Short drawings skip rANS table building entirely; repeated surfaces can share a field in the directory. |
| [Parquet ALP, 22 Sep 2026](https://parquet.apache.org/blog/2026/09/22/alp-adaptive-lossless-floating-point-encoding-in-apache-parquet/) and [Pco](https://github.com/pcodec/pcodec) | Identify a latent regularity and preserve the remainder. A decimal lattice alone is a poor bet for deformed synthetic geometry. |
| [GSICO](https://github.com/pedrogcmartin/GSICO), [4DGS-compression](https://github.com/X13-A/4DGS-compression), [splats4D](https://github.com/adamraudonis/splats4D/blob/main/docs/FORMAT.md) | Structured maps, separately coded textures and seek indices. A lossless intermediate image codec does not recover a quantized source. |
| [C3](https://github.com/cwida/C3), [fc](https://github.com/xtellect/fc), [gorilla-tsc](https://github.com/Makeph/gorilla-tsc) | Learn inter-column relationships, allow several numerical models, and remember recent differences. Limit the number of candidate trials and long serial bit dependencies. |
| [Jiffy](https://arxiv.org/abs/2209.08196), [meshoptimizer format](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_meshopt_compression/README.md) and [CRAM codecs](https://samtools.github.io/hts-specs/CRAMcodecs.pdf) | Omit invalid samples, use small alphabets, escapes, interleaving and literal bypass. A serial bit decision per possible pixel is an expensive default for sparse art. |
| [LOCO-I](https://pubmed.ncbi.nlm.nih.gov/18262969/), [JPEG XL modular coding](https://cloudinary.com/blog/jpeg-xls-modular-mode-explained) and [Lorenzo prediction](https://digital.library.unt.edu/ark:/67531/metadc1404787/) | A small causal neighborhood often beats a sophisticated search. A mixed difference cancels a locally affine quantity exactly. |

## Session 2 — Reverse the measurement, without depending on the generator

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
has jumped. The empirical clue was asymmetry: on selected fine neighborhoods
of the first Showa drawing the entropy of the right pixel's red-minus-green
difference was about 2–3 bits from the left versus over 5 from above. This
is a useful predictor, not an assumption about the original export.

**Don't bake in someone's art direction.** In the refitted stream there is
a deterministic relationship between surface and outline. The first probe
checked the generating code's exact opacity window and pigment rule. The
shipped encoder instead learns which opacities carry overlays, falls back
to an explicit occupancy map, selects a pigment gain and codes all remaining
differences. It never requires a particular artist's alpha range or palette.

## Session 3 — A field can be simpler than the points sampling it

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

The stronger effect was across drawings. A scene can change color and
subdivision continuously but keep a stable depth field at a coordinate.
The directory can carry one Zstd-compressed field, separated by center
parity. The model uses the last observation at a site; it does not require
the last drawing to be decoded. An encoder probe charges for the field and
rejects sparse agreement. Individual drawings can still ignore it. Repeated
geometry then needs only a flag, or compressed XOR exceptions. A different
path hashes runs of geometry to an independent anchor and separates sparse
paint changes. Hash equality only proposes a candidate: bytes decide.

## Session 4 — An IEEE float is an interval observation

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
one representable step away. One sweep was worthwhile; another saved only
about 21 KB on the procedural development clip. Midpoint tie rules and
coefficient truncation mean a projection is **not** a proof. Re-evaluate
the actual stored coefficients with the same phase recurrence as the
reader and send exact modular bit corrections. A bad fit simply stays
outside the modeled region.

For less regular patches we borrowed a device from reduced-order PDE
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
predicts one byte. Both leave exact remainders. This static control is
separate from the animation score.

## What would falsify the design?

* Randomly moving, unstructured particles break correspondence and low rank.
  An arbitrary bit pattern cannot be guaranteed to shrink. The literal
  fallback caps packet bytes at raw length; the directory still costs space.
* A silhouette or matte change can alter both the slope field and the
  neighborhood. Test by artist, camera, exporter, cut and rig. Fresh excerpts
  from the same clip do not establish studio-wide generality.
* A fast fit may lose playback time to extra memory traffic. Compare paired
  serial passes, shuffled seeks and threaded encode separately; a short
  asset can be dominated by table setup. For a future speed pass, measure
  the cost of plane transposes and fuse them with the renderer's actual
  output layout before adding a device backend.
* A promising further experiment is a sparse additive motion dictionary
  shared across limbs: learn small relative transforms, choose support by
  estimated saved bits, and keep the exact word residual. Another is to
  infer multiple min/max factors on occlusion boundaries. Both should
  compete against the cheap predictor with **all** side information
  charged. Neither is counted as a result here.

## Round 2: spend work where it changes the answer

The [new results](round2/README.md) separate improvements to the algorithm
from a change in the test population. Two useful reference points were
[Tavakoli's December 2026 3DGSComp tutorial](https://arxiv.org/abs/2612.09004)
and its [small implementation](https://github.com/hrtavakoli/3DGSComp),
which make the cost of per-channel static rANS explicit, and
[GS-NFS, June 2026](https://arxiv.org/abs/2606.05650), which puts parallel
data movement at the center of dynamic splat streaming. Neither provides a
direct comparison: the former quantizes attributes; the latter targets
GPU streaming and rendering quality. We need every original word on CPU.

**Try to disprove the need for a table.** A small alphabet does not imply a
cheap decoder. The frequency model has to be read, the inverse table filled
and the working set touched even when a drawing contains few symbols.
The short representation puts corrections alongside metadata in one Zstd
frame. We extended that path to 8,191 surface points, reusing the existing
flag. Applying a longer level-5 match search universally was unattractive
in development: on a walk sequence it cost nearly twice the encoding time
for about a tenth of a percent fewer bytes. Keep it only in the upper
part of the compact range. These thresholds are encoder heuristics, not
mathematical constants.

**Move decisions out of the point loop.** An entire drawing already tells
the decoder whether it uses a palette, one-sided derivatives or the alternate
field. Dispatch once on those flags. Keep a frontier sized to the padded
image width; a unit cell writes one slot. Suppress unnecessary slope work
when the flat mode has no escapes. Allocate overlay storage only as needed.
Making a fresh lookup workspace for every drawing still left setup overhead,
so a decoder owns its scratch buffers across draws. Independent decoders
need no locks or thread-local state. The tradeoff is retained capacity.

**Price filters the way a database samples pages.** A stride through a flat
array can miss the short runs a real compressor sees. Instead take eight
contiguous strips spanning the drawing. Score the possible transforms on
those strips, then apply just the selected filter per byte column in blocks,
carrying the previous value over block boundaries. Above 4,096 records,
the expensive candidate comparison touches a bounded sample even as the
final pass grows. The ordered packet already transmits its choices.
An adversarial distribution can mislead the *price*, never the inverse.
The capture control demonstrates the cost: 55.2% less encode time versus
first Flux, but a 0.33% bigger file.

**Change traversal without changing arithmetic.** For the motion model,
reassemble up to four changing byte columns in one loop. For the patch
model, process complete groups of ranks two through four directly, keeping
the original order of floating-point additions. The rounding corrections
depend on that order. Keep a general path at the edges. The new deer rig
did not benefit, so this is not a general claim about skeletal animation.

The next useful stress test is a fresh set of skinned and particle effects
with changing topology. A promising direction is to price a lane twice:
once as independent vertices and once conditioned on a locally predicted
surface area. Charge the index and inverse cost of selecting between them.
The present results do not include that experiment.
