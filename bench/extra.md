# Extended SplatReel inputs

These five clips add 597 drawings. Keep results separate from the original
[21-clip benchmark](README.md). [extra.json](extra.json) pins the sources,
conversion settings, credits and SHA-256 digests. No assets are bundled.

| Split | ID | Drawings | Selection at 24 Hz | Record width |
|---|---|---:|---|---:|
| Development | `llamigos-long` | 192 | Frames 1680–1871 at 960 × 540 | 16 B |
| Test | `spring-long` | 240 | Frames 5280–5519 at 1146 × 480 | 16 B |
| Held out | `held-coffee` | 120 | Frames 1080–1199 at 1146 × 480 | 16 B |
| Held out | `held-armoredcatfish` | 15 | First action, Attack, from tick 0 | 32 B |
| Held out | `held-figure` | 30 | First action from tick 0 | 32 B |

The two longer clips exercise sustained throughput and prefetch. Their
170,507,040 and 143,287,440 fitted bytes come from new, contiguous intervals
of previously used films. Neither interval overlaps the original selections.
Each clip starts at tick zero with a one-tick hold per drawing. The first
drawing is the only forced cut. WSP can insert additional keys.

The new held-out set uses a different film and two previously unused models.
It tests transfer within the same studios and conversion tools. We fixed
the sources and frame windows before measuring SplatReel. The rig adapter rejected
Anglerfish because coincident vertices had different skin weights or joints.
The next model alphabetically, ArmoredCatfish, passed the same check. Keep this
split out of tuning. Report the first evaluation against a frozen codec
separately from later regression runs.

## Reproduce

Follow the [build and dependency instructions](README.md#reproduce). Save
each source URL under its `file` name in `../assets`. Use a fresh output
directory. From the repository root, prepare the development and test clips
and replay a WSP with the native reader.

```sh
python bench/prepare.py --extra ./matte target/release/wsp ../assets ../extra
target/release/wsp unpack ../extra/llamigos-long.wsp ../replayed
cat ../replayed/*.raw | sha256sum
target/release/splatreel bench ../extra/llamigos-long.wsp 7
cargo run --release --locked -p sub-windsplat-cli --example splatreel-scale -- \
    7 1,4,12 ../extra/llamigos-long.wsp ../extra/spring-long.wsp
```

Use the final `ID.wsp` files. The numbered WSP files are intermediate stages.
The script checks source hashes and warns if a final WSP differs. Compare
`records_sha256` against the concatenated drawing files in timeline order
(`.raw` for films, `.splat` for rigs). Check this digest before comparing
sizes. Video decoding and floating-point libraries can change the inputs.
The reference runs used Linux, Python 3.14.4, NumPy 2.4.2, Pillow 12.3.0,
OpenCV 4.13.0.92 and GCC 15.2.0 with the original pinned matte fitter.

Request the held-out inputs explicitly when ready for evaluation.

```sh
python bench/prepare.py --extra ./matte target/release/wsp ../assets ../extra \
    held-coffee held-armoredcatfish held-figure
```

## Sources

Film frames are zero-based and inclusive. The fitter receives RGB frames
with a cyan border and grid padding. Only Llamigos is resized. The rig
adapter samples one oriented point per distinct bind position and estimates
radii from the deformed surface. These conversions precede lossless coding.

* [Caminandes 3: Llamigos](https://studio.blender.org/blog/caminandes-3-caminandes-on-creative-commons-blog/),
  Blender Institute / Blender Foundation, CC BY.
* [Spring](https://studio.blender.org/projects/spring/pages/about/),
  © Blender Foundation | cloud.blender.org/spring, CC BY 4.0.
* [Coffee Run](https://studio.blender.org/projects/coffee-run/pages/licensing/),
  (CC) Blender Foundation | studio.blender.org, CC BY 4.0.
* [Animated Cute Fish Pack](https://quaternius.com/packs/cutefish.html),
  Quaternius, CC0 1.0. GLB via trebeljahr/quaternius-showcase.
* [Rigged Figure](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/RiggedFigure/README.md),
  © 2017 Cesium, CC BY 4.0. GLB via KhronosGroup/glTF-Sample-Assets.
