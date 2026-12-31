# Local face tracking with GNM Lite

[gnm.mjs](../web/gnm.mjs) estimates one head at a time. It returns image
landmarks and numeric parameters for a mesh-free fitter. The module never
downloads weights, reads a mesh, uploads frames or compares identities.
Use HTTPS or localhost. Select files from the
[pinned GNM Lite bundle](https://huggingface.co/sayakaaiart/gnm-v4-lite/tree/5c626890145ff9773ec131a3516e336d206893e8).
See [credits](../NOTICE.md).

| Local files | What they enable |
|---|---|
| `params.onnx` (1.87 MB) | 729 GLR v4 pixel pairs and a row-major 3×3 camera matrix |
| Add `landmarks.onnx` (33.32 MB) or `landmarks_fp16.onnx` (17.14 MB) | RGB or RGBA image and a face box |
| Add `face_detector.onnx` (0.23 MB) | Image with automatic YuNet cropping |
| Add `geometry.npz` (2.48 MB) | 729 camera-space splats per frame, in landmark order |

Run [`web/install-ort.sh`](../web/install-ort.sh) with the directory of a
local `onnxruntime-web@1.31.1` package. It stages the runtime in `web/ort/`.
For example, after [building the browser codec](web.md#build), run

```sh
npm install --prefix target/face-runtime --no-save onnxruntime-web@1.31.1
web/install-ort.sh target/face-runtime/node_modules/onnxruntime-web
python3 web/serve.py
```

Under **Local models** choose **Model folder** or **Files** in the fitter. **Remember file locations**
is opt-in on browsers with file handles. To use a textured head, include
`geometry.npz` and choose the portrait mode. The model and compression
selectors are independent, so CPU tracking can feed a WebGPU encoder or
WebGPU tracking can feed CPU workers.

For a 3D head, **Head shape** offers a per-frame estimate, a lock on the
first clear frame or **Whole shot · two passes**. The last choice uses
all valid estimates within each continuous face track. It can project a
later pose back to the beginning of a profile turn. The worker keeps
about 12 kB of observations per tracked frame in memory and reads the
selected images again for the fit. A supplied landmark reference takes
priority from its frame. Divide clips at known scene cuts.

The CPU example uses `ort.wasm.min.mjs`, `ort-wasm-simd-threaded.mjs`
and `ort-wasm-simd-threaded.wasm`.

```js
import * as ort from "./web/ort/ort.wasm.min.mjs";
import { openGnm } from "./web/gnm.mjs";
import { pickModels, restoreModels, forgetModels } from "./web/model-files.mjs";

ort.env.wasm.numThreads = crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 1) : 1;

// On a later visit, check permissions without displaying a picker.
const saved = await restoreModels();
// Call from a button. Pass false for directory to select individual files.
async function chooseTracker(directory, remember) {
    const files = saved.status === "ready" ? saved.files : await pickModels({ directory, remember });
    return { files, tracker: await openGnm(ort, files) };
}
// On the user's Forget action, await forgetModels().
```

[Selection](../web/model-files.mjs) recognizes the five filenames above
and the [pinned subject and depth models](guides.md#local-model-files).
The fitter uses the tracking and depth models only when you choose those
options. Use **Protect facial detail** to switch off the face model in a
full-frame fit.
It reads a folder's top level or accepts up to 64 entries from a file
selection. With permission it remembers only the chosen file handles in
IndexedDB. Restore checks read access, file presence and size without a
prompt. It reports `ready`, `none`, `permission`, `missing` or `unavailable`.
Opening a model or basis also checks its SHA-256. Forget removes the handles from
this origin and leaves local files intact. Where system pickers are missing,
pass an ordinary `<input type="file" multiple>` element's `.files` directly
to `openGnm(ort, files)` each visit.

Use `await tracker.track(imageData)` for detection, or pass a second argument
`{ box: [x, y, width, height], camera }` with a pixel box. The default camera
uses a 60° diagonal field of view. For existing GLR points use
`await tracker.estimate(points, camera, sigma)` with flat arrays. Uncertainty
is optional. A rejected estimate returns `null`. A success returns `points`,
`sigma` (crop fractions), `camera`, `expression`, `identity` (shape coefficients),
`rotations`, `translation` and `valid`. Await each frame, call
`await tracker.reset()` between subjects and `await tracker.close()` when done.

WebGPU is optional. Use `ort.webgpu.min.mjs` with
`ort-wasm-simd-threaded.asyncify.{mjs,wasm}` and pass `{ provider: "webgpu" }`
to `openGnm`. Only the landmark network requests WebGPU. It prefers the full-precision graph
when both are selected and permits CPU fallback. The detector and parameter
estimator stay on the CPU.

## Fit a sparse head

Pass the same selected files to [openHead](../web/gnm-head.mjs). It verifies
the pinned geometry archive and inflates six numerical arrays using
`DecompressionStream("deflate-raw")`. The fit uses four joints, a reduced
landmark basis and current image colors. No triangle data is required.

```js
import { openHead } from "./web/gnm-head.mjs";

// Call from a button with an ImageData and the user's remember preference.
async function fitImage(imageData, remember) {
    const { files, tracker } = await chooseTracker(true, remember);
    try {
        const head = await openHead(files);
        const face = await tracker.track(imageData);
        const records = head.fit(imageData, face);
        return { records, fallback: head.fallback };
    } finally {
        await tracker.close();
    }
}
```

For a sequence, reuse the tracker and head. On a clear frame, use
`head.fit(imageData, face, { keyframe: true })` to
lock shape and pivots. Passing `{ reference }` instead also calibrates depth,
offsets and scales from a 23,328-byte `Uint8Array` in the
[native reference format](gnm-native.md#guiding-the-fit-with-a-keyframe-or-reference).
A missing fit at a requested anchor throws. To try a rigid refit when
the parameter estimator rejects a pose, request
`tracker.track(imageData, { keepLandmarks: true })` and pass that result
to `head.fit`. The returned observations can have `valid: false`.
Check `head.recovered` for a rigid refit. Its shape can follow the image
while missing a change in expression. When fitting fails, `head.fallback`
becomes true and the output is a 27×27 grid sampling the current frame.
Loss clears the anchor. Call `head.reset()` at cuts and redetections.
Set a cut when changing between grid and head. Use the same `camera` for
tracking and fitting, especially for missed frames with custom intrinsics.
When an external estimate omits sigma, fitting assumes 1% crop uncertainty.
Pass these records to the [worker encoder](web.md#encode-fitted-drawings)
with stride 32 and `{ profile: "human" }`. Lossless recovery starts at
the fitted bytes.

See the [whole-shot and WebGPU results](../bench/fitting.md) for the
two-person bridge shot and a 100-frame synthetic sequence.

## CPU check

On the model bundle's 384×480 synthetic example, five warm tracking calls took
a median **299.2, 94.5 and 71.4 ms** at 1, 4 and 8 Wasm threads respectively.
The initial detection and two landmark passes took 724.6, 288.5 and 291.7 ms
after separate model setup of 422.2, 426.2 and 437.1 ms. These single-image
observations used a Ryzen 9 7900X, Linux, headless Vivaldi 8.3.4191.64,
GPU disabled and FP32 landmarks. Threaded runs used cross-origin isolation.
The browser uses a 640-pixel detector input and bilinear crops. It rejected
a blank frame. Origin-private test files verified IndexedDB restore after
reload, missing-file detection and forget.
Multi-file selection also ran in the browser fitter. The native directory permission prompt was not tested.

On the 100-frame synthetic `set_01` development clip, JavaScript and Python
fits given the same model outputs differed by at most 0.18 µm per
coordinate and one level per color channel across unanchored, locked and
calibrated runs. The fallback grids matched byte for byte.
