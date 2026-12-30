# SubWindSplat

A bit-exact, `#![no_std]` + `alloc` Rust implementation of the **WindSplat** (`WSP2`–`WSP6`, v0.6.0) lossless seekable animated splat container format and codec.

- **Canonical repository:** <https://git.exil.es/algo/SubWindSplat>
- **GitHub mirror:** <https://github.com/sub-net/SubWindSplat>

## Crates

- **`sub-windsplat-core`** (`sub_windsplat_core`): `#![no_std]` + `alloc` library implementing the complete WindSplat container and codec stack (`WSP2` ordered/spatial, `WSP3` two-layer lattice + 9-model rANS + DP planner, `WSP4` persistent trajectory tracking + 41-model context rANS, `WSP5` footprint quadtree + 100-model detail rANS, `WSP6` 8-state batched binary rANS + refined tables + `ComputeSite`/`ComputePatch` GPU reconstruction feeder).
- **`sub-windsplat-cli`** (`wsp`): command-line tool (`pack`, `track`, `tree`, `accelerate`, `info`, `verify`, `bench`, `extract`, `unpack`, `compare`).

## Cargo Features (`sub-windsplat-core`)

| Feature | Default | Description |
|---|---|---|
| `std` | yes | Enables `std::fs::File` / `Write + Seek` adapters and `crc32fast/std` |
| `zstd` | yes | Native `libzstd` backend (`ZstdCodec`) via `zstd-safe` for fast encode & decode |
| `ruzstd` | no | Pure-Rust `#![no_std]` Zstandard decoder (`RuzstdDecoder`, zero C code; compiles on `x86_64-unknown-none` and `wasm32-unknown-unknown`) |
| `rayon` | no | Deterministic data-parallel offline encoding (`parallel::*`), bit-exact with single-threaded mode |
| `zstd-pkg-config` | no | Link system `libzstd` via `pkg-config` instead of bundled `zstd-sys` |

## Usage

```bash
# Inspect, verify, and benchmark a stream
wsp info stream.wsp
wsp verify stream.wsp
wsp verify --decoder ruzstd stream.wsp
wsp bench stream.wsp

# Full WSP3 -> WSP6 pipeline (add --parallel for multi-core bit-exact encoding)
wsp pack out3.wsp --stride 16 --grid 1280 800 --lattice --group 4 --motion --level 9 --timeline timeline.tsv
wsp track out3.wsp out4.wsp --level 9
wsp tree out4.wsp out5.wsp --level 9
wsp accelerate out5.wsp out6.wsp --level 9
```

## License & Attribution

MIT — see [LICENSE](LICENSE) and [NOTICE.md](NOTICE.md). Based on upstream [WindSplat](https://github.com/waltwildwest/wind-splat) (MIT, Copyright 2026 WindSplat contributors).
