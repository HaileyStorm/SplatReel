# WebGPU for SplatReel

The [browser backend](../web/gpu.mjs) writes standard SRL1 ordered packets
with literal and repeat fallbacks. It accepts 16- and 32-byte records.
The GPU applies byte predictors and transposes the planes. Rust in Wasm
selects predictors, runs Zstandard, writes the directory and verifies CRCs.
All [packet kinds](format.md) remain readable. Existing surface, rig and
other specialized packets decode in Wasm. A host read containing only CPU
packets skips GPU submission. Device playback uploads those records for
the renderer.

The ordered profile trades some compression for parallel work. See the
[desktop measurements](../bench/desktop.md) and compare complete file sizes
and wall times with the [adaptive worker pool](web.md) on your data.
For small drawings or a single seek, the cost of moving bytes
to and from the device can dominate. Use a dedicated worker if synchronous
Wasm preparation and compression would block the UI.

## Use

Run [web/build.sh](../web/build.sh) as described in [web.md](web.md). Serve
the generated `web/pkg/` directory, `gpu.mjs`, `gpu.wgsl` and `verify.wgsl` together over
HTTPS or localhost. A browser with WebGPU and a compatible adapter is
required. The example takes fitted records, timeline rows and an options
object in the same shape as the worker pool.

```js
import init, { ReelDecoder, ReelEncoder } from "./web/pkg/reel_wasm.js";
import { ReelGpu } from "./web/gpu.mjs";

await init();
const gpu = await ReelGpu.create();

async function roundTrip(options, drawings, tick) {
    const { stride, width, height, fpsNum, fpsDen, group } = options;
    const encoder = new ReelEncoder(stride, width, height, fpsNum, fpsDen, group);
    let decoder;
    try {
        for (const d of drawings) {
            encoder.add(d.records, d.frame, d.hold, d.cut ?? false, d.lens ?? [0, 0, 0, 0]);
        }
        const file = await gpu.encode(encoder);
        decoder = new ReelDecoder(file);
        const i = decoder.find(tick);
        const [records] = await gpu.decode(decoder, i, i + 1);
        return { file, records };
    } finally {
        decoder?.free();
        encoder.free();
    }
}

// Call roundTrip as needed, then gpu.destroy() when finished with this device.
```

Reuse the instance for serialized operations. `ReelGpu.create({ device })`
accepts a caller-owned GPUDevice. `destroy()` releases the codec buffers
and destroys only a device it created. Initialization rejects if WebGPU
is unavailable. Applications can fall back to `openReel` or use the direct
Wasm bindings.

`gpu.decode(decoder, first, end)` takes a half-open range of drawing indices.
It returns an array of Uint8Array views in timeline order. Each contains
records in painter order. For repeated playback, allocate an output buffer
once for the open decoder and reuse it on subsequent calls.

```js
const into = new Uint8Array(decoder.raw_bytes(first, end));
const frames = await gpu.decode(decoder, first, end, { into });
```

The output array holds views of the supplied buffer. Reserve the entire
requested range, excluding any earlier keys. Do not pass Wasm memory or
detach the buffer during the call. Wait for consumers to finish before
overwriting the same slots. Each batch passes its CRCs before it writes
to `into`. A later error can leave earlier batches in place.

Keep ranges bounded. The [planner](../crates/sub-windsplat-core/src/reel/device.rs)
processes at most 4,096 jobs and 64 MiB per batch including any earlier keys.
Without `into`, keeping a view alive retains all requested rows in its batch,
so copy just the frames you need with `.slice()`. For encoding, a batch
boundary starts another independent drawing. All requested cuts, lens bits,
start ticks and holds survive.

## Render directly on the device

The [gallery renderer](../demo/device.mjs) uses the same device for
decoding and drawing. It copies spans into a six-drawing playback window
and draws instanced splats with [WGSL](../demo/render.wgsl). See the
[live player](https://haileystorm.github.io/splatreel/) and [CPU and GPU
image comparisons](../bench/desktop.md#rendering-the-demos).

`gpu.visitDevice(decoder, first, end, visit)` calls
`visit(buffer, firstIndex, spans, device)` after verifying each batch.
Each span gives `offset` and `size` in bytes in a GPU buffer that supports
storage, vertex input and copy source. The GPU computes tile checksums.
Only the checksums return to the CPU. Submit render or copy commands
on the supplied device before the callback resolves. The next batch can
reuse that buffer. See [the implementation](../web/gpu.mjs).

To use separate CPU and GPU jobs, create a normal worker pool and a GPU
instance, then use `Promise.all` with the CPU encode and GPU decode, or
the reverse. The [duplex benchmark](../web/duplex-bench.mjs) compares both
directions with serialized runs and checks the outputs.

```js
// cpuPool is an openReel pool. gpu, reader and encoder are independent
// objects as in the example above. Each line runs two jobs concurrently.
const [adaptive, gpuFrames] = await Promise.all([
    cpuPool.encode(options, drawings), gpu.decode(reader, 0, count),
]);
const [ordered, cpuFrames] = await Promise.all([
    gpu.encode(encoder), cpuPool.read(),
]);
```

## Measure

From a browser module served alongside the built assets, pass an existing
SplatReel clip to the [benchmark](../web/gpu-bench.mjs). Set `reuse: true`
to allocate one playback buffer before warm-up. Omit it to time independent
output allocation on each pass.

```js
import { bench } from "./web/gpu-bench.mjs";

const response = await fetch("./sample.sreel");
if (!response.ok) throw new Error(String(response.status));
const source = new Uint8Array(await response.arrayBuffer());
const { file, results } = await bench(source, { passes: 5, reuse: true });
console.log(results);
```

The driver prepares drawings outside the clock, treating each independent
input drawing as a cut. After a warm-up it reports medians for encoding
and decoding the **new ordered stream**, plus direct Wasm read times for
that same file. Input loading, reference decoding, adding source drawings
to the encoder, opening the decoder, rendering and comparison are outside
the timers. It compares each decoded record with the input through both
the WebGPU and CPU paths, checks options, forced cuts, hold endpoints and
camera bits, and seeks to a delta in isolation when one exists.

`gpu.adapterInfo` contains the details exposed by the browser. Record the
browser build, adapter and driver separately when reporting results.
`gpu.setupMs` includes shader fetch, device acquisition and pipeline creation.
A software adapter such as SwiftShader is useful for compatibility testing.
Report it separately from hardware results.

`gpu.last` contains timings for the latest completed operation.
The benchmark reports medians for the following fields in `forward`,
`inverse` and `resident`.

| Field | Meaning |
|---|---|
| `ordered`, `fallback` | Ordered jobs and CPU copy jobs, including any extra key. Forward counts precede the literal or repeat decision. |
| `bytes`, `dispatches` | Payload bytes sent to the GPU and the number of compute dispatches. |
| `deviceMs` | GPU timestamps around compute dispatches, subject to browser timer precision. Null without timestamp queries or dispatches. |
| `uploadMs`, `readbackMs` | Host time in queue writes and accessing or copying mapped output. Wasm consumes encoder planes directly from the mapping. |
| `waitMs` | Host wait for submitted work and readback mapping. Includes queued transfers and device time. |
| `transformMs` | Wall time from scheduling a GPU batch through obtaining JS output, including setup of buffers, transfer and synchronization. |
| `totalMs` | Full operation including Wasm preparation, JS interop, GPU work, host compression or decompression and checks. |

These intervals overlap. Do not add them or interpret queue-write time as
physical bus time. The [shader](../web/gpu.wgsl) groups four lanes per word
and 512 records per tile. It handles unaligned plane ends explicitly. A
parallel scan reconstructs each tile. Longer dependencies use a scan of
tile totals and a final pass restoring carries and key bytes together.
