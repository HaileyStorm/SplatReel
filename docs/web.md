# SplatReel in a browser or Node.js

[openReel](../web/reel.mjs) reads and writes `.sreel` files and seeks by timeline tick. It runs the Rust codec and Zstandard in persistent
WebAssembly workers. It needs neither shared memory nor cross-origin
isolation. For an ordered GPU profile see [WebGPU](webgpu.md).

## Build

Use Rust with the `wasm32-unknown-unknown` standard library, Clang with a
WebAssembly target and the `wasm-bindgen` CLI matching [Cargo.lock](../Cargo.lock).
With rustup, run these commands from the repository root.

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked --version 0.2.131 wasm-bindgen-cli
web/build.sh
```

The [build script](../web/build.sh) selects the optional `reel` feature,
enables Wasm SIMD for ordered and vertex decoding and generates `web/pkg/`.
Set `CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS=""` to build without
the SIMD option. The default Rust crate still builds the pure-Rust WSP and
Atlas readers without libzstd.

Serve `reel.mjs`, `worker.mjs` and `pkg/` together over HTTP or HTTPS, on the
same origin as the application. Serve JavaScript as `text/javascript` and
Wasm as `application/wasm` for streaming compilation. The generated
`pkg/reel_wasm.d.ts` describes the lower-level synchronous bindings. If
using those directly, call `.free()` on each Wasm object when finished.

## Fit a video or image

The [hosted fitter](https://haileystorm.github.io/splatreel/fit/) runs
locally in the browser. In the [3D sample](https://haileystorm.github.io/splatreel/fit/#scene)
choose **Fit and encode** to use the built-in depth buffer. Move the
camera, uncheck the gap fill or scrub the comparison. For external
images and video see [masks, tracking and depth](guides.md).

After building, run `python3 web/serve.py` and open the printed local URL.
Choose a video or still, a sample rate for video and a size, then select
**Fit and encode**. Compare the fitted preview with the source, scrub
and save the `.sreel` file. The sample rate and size apply to the fit.
The source media stays on the machine. The server serves the local web
application and optional runtime files.

The full-frame path works without face tracking. For portraits, follow the
[local model setup](gnm-web.md). A full-frame guide can be one registered
`.raw` drawing or a timed 16-byte `.sreel` clip. For a head, supply one
729-point `.splat` drawing or a matching sequence of landmark drawings.
A multi-drawing guide must match dimensions, stride and tick rate.
A new landmark reference takes effect at the start of each hold.
For a head that turns away, try **Whole shot · two passes**. A later
clear view can guide earlier frames. The default fit is single-pass.

## Stage a static site

To host just the gallery, use the [demo instructions](../demo/README.md).
To include the fitter, [stage the pinned local runtime](gnm-web.md)
and add its license and third-party notices. The following commands
retrieve those two documents and build a fresh site folder.

```sh
upstream=https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.1
curl -fL "$upstream/LICENSE" -o web/ort/LICENSE
curl -fL "$upstream/ThirdPartyNotices.txt" -o web/ort/ThirdPartyNotices.txt
python3 demo/source/site.py target/gallery-with-fitter --fitter
python3 -m http.server 8000 --bind 127.0.0.1 --directory target/gallery-with-fitter
```

The [stager](../demo/source/site.py) verifies the runtime files against
[the distribution hashes](../demo/source/ort.sha256). It includes no
model weights. Open the gallery at `/` or the fitter at `/fit/`. The
extra ONNX Runtime files load only on model-assisted runs. Where the
browser lacks cross-origin isolation the model runtime uses a single
Wasm thread. The codec worker pool is independent.

## Read, seek and prefetch

```js
import { openReel } from "./web/reel.mjs";

const response = await fetch("./showa.sreel");
if (!response.ok) throw new Error(String(response.status));
const clip = await openReel(await response.arrayBuffer(), { workers: 4 });
try {
    const i = clip.find(12);
    const { frame, hold, lens } = clip.entry(i);
    const records = await clip.decode(i);
    console.log(frame, hold, lens, records.byteLength, clip.options);

    // Copy up to eight drawings into timeline-ordered Uint8Arrays.
    const drawings = await clip.read(i, Math.min(i + 8, clip.length));
    console.log(drawings.length);
} finally {
    clip.close();
}
```

The source is a complete `Uint8Array` or `ArrayBuffer`. The default is one
worker. Specify 1–64, or pass a precompiled `WebAssembly.Module` in
`{ workers, module }` to reuse code across pools. Keep a pool open between
seeks. Each worker owns its compressed clip, directory, prediction field,
one anchor cache and reusable decoder buffers. More workers cost more
memory and startup time.

* `length` counts drawings. `find(tick)` searches the validated directory
  locally and rejects ticks outside the timeline. A hold maps to one drawing.
* `entry(i)` returns `frame`, `hold`, `lens` (four f32 values), `count`, `key`,
  `cut`, `coding` and `crc`. A cut here means an independent drawing. The
  [format](format.md) does not identify which cuts the author requested.
* `decode(i)` checks packet and reconstruction CRCs and returns fitted
  records in painter order. Requests for the same key use the same worker.
* `read(start, end)` returns an ordered array for a half-open range.
  `await clip.visit(start, end, async (i, records) => { ... })` instead
  processes one batch per worker at a time. Callbacks can overlap and arrive
  out of order. The pool schedules larger jobs first and prefers key
  boundaries. Decoded buffers transfer to the caller and remain valid.
* `close()` terminates the workers and rejects pending worker requests.
  A failed visit can already have delivered some drawings.

## Encode fitted drawings

```js
import { openReel } from "./web/reel.mjs";

async function pack(firstPose, secondPose) {
    const pool = await openReel(undefined, { workers: 4 });
    try {
        return await pool.encode(
            { stride: 16, width: 1280, height: 720, fpsNum: 24, fpsDen: 1, group: 4 },
            [
                { frame: 0, hold: 2, cut: true, lens: [24, 0, 0, 1], records: firstPose },
                { frame: 2, hold: 1, lens: [24, 0, 0, 1], records: secondPose },
            ],
        );
    } finally {
        pool.close();
    }
}
```

Use a nonempty byte array per drawing and a 16- or 32-byte stride. Keep
inputs unchanged until the promise resolves. Omitting `cut` permits
prediction and omitting `lens` supplies four zeros. The result is a complete
SRL1 `Uint8Array`. A pool opened for playback can also encode.

The pool copies each input view into a temporary transferable buffer,
leaving caller buffers attached. For 16-byte clips it learns the common
field once, then transfers those same temporary buffers to the workers
encoding the groups. The [joiner](../crates/sub-windsplat-core/src/reel/join.rs)
checks options, exact field bytes, timeline, directories and packet CRCs,
rebases key indices and offsets, and writes one field in the final file.

The third argument accepts a `profile` of `"adaptive"` (the default),
`"ordered"`, `"human"` or `"best"`.
`pool.encode(options, drawings, { profile: "best" })` compares ordered
and predictive coding per drawing and per selected region. See the
[encoder choices](format.md#encoder-choices). Only `"ordered"` uses the
optional WebGPU forward transform.

`pool.encodeStream(options, source, settings)` accepts an iterable or
async iterable of the same drawings. It copies each input before requesting
the next one, so producers can reuse their buffers. The first window supplies
a field for following windows. When comparing field costs, best keeps both
sets of compressed parts until it can choose the smaller complete file.
The result is one byte array. It still needs memory for the compressed file.

Worker batches are bounded by 64 MiB and 4,096 drawings. Use `batchBytes`
to lower the budget. Single drawings stay whole. The in-memory writer can
learn a field from a bounded suffix of a large input. Splitting a group
adds an independent key, so different batch limits can change the size.

## Measuring a pool

See [measured throughput and startup](../bench/desktop.md#cpu-and-webassembly)
for one to twelve workers, and the [GPU comparison](../bench/desktop.md#gpu-codecs)
for ordered jobs. [The player](../demo/README.md) shows how to decode,
draw and inspect individual records without selecting models.

The [benchmark driver](../web/bench.mjs) times complete `read` and `encode`
operations after warm-up, including the worker transfers, checksums and
assembly. It reports startup separately. It marks all input self-keys as
cuts, which can change grouping compared with encoding the original inputs.
A fresh worker checks options, camera values, both ends of every hold and
the actual records in shuffled order.

## Reproduce

Use the [native example](../README.md) or the [benchmark fixtures](../bench/README.md#reproduce)
to prepare SRL1 files. Serve the built files, `bench.mjs` and the clips together.
For Showa, run these commands from the repository root with a fresh output path.

```sh
target/release/splatreel encode showa.wsp web/showa.sreel
python3 -m http.server 8000 --bind 127.0.0.1 --directory web
```

At `http://127.0.0.1:8000/`, run this in the browser console or a module.

```js
const { measure } = await import("./bench.mjs");
const source = new Uint8Array(await (await fetch("./showa.sreel")).arrayBuffer());
for (const workers of [1, 4, 8, 12]) {
    const { results } = await measure(source, workers, 5);
    console.log(results);
}
```

The same driver also runs with Node.js 22.22.1. The optional
`REEL_BENCH_OUT` directory must already exist. Files are created exclusively.

```sh
mkdir target/web-output
REEL_BENCH_OUT=target/web-output node web/bench.mjs 1,4 5 web/showa.sreel
target/release/splatreel verify target/web-output/4-showa.sreel showa.wsp
```
