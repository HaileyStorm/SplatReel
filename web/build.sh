#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
# SIMD enables the ordered-plane inverse (also used for vertex packets).
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="${CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS--C target-feature=+simd128}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target}"
cargo build --locked --release -p sub-windsplat-wasm \
    --features reel --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir web/pkg --out-name reel_wasm \
    "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/sub_windsplat_wasm.wasm"
