#!/bin/sh
# Stage a self-hosted ONNX Runtime Web distribution. No network access.
set -eu
package=${1:?Pass the path to a local onnxruntime-web package}
out=$(dirname "$0")/ort
mkdir -p "$out"
for f in ort.wasm.min.mjs ort.webgpu.min.mjs \
    ort-wasm-simd-threaded.mjs ort-wasm-simd-threaded.wasm \
    ort-wasm-simd-threaded.asyncify.mjs ort-wasm-simd-threaded.asyncify.wasm; do
    cp "$package/dist/$f" "$out/$f"
done
