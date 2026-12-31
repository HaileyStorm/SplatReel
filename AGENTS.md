# FluxSplat project guidance

Inherit the global Codex operating policy and applicable skills. Read the README,
`docs/design.md`, and `docs/format.md` before changing the Flux codec.

- Improve the lossless codec and extend Flux encoding and decoding to the GPU.
  Choose CUDA, WebGPU, or a combination based on the intended workloads and
  measured results. The existing `sub-windsplat-wgpu` paths address WSP and
  Atlas; they do not currently decode or encode Flux streams.
- Preserve exact fitted-record bytes, painter order, timing, holds, and camera
  metadata. Keep existing FLX1/FLX2 reads compatible unless an explicitly
  documented format change is authorized. Validate actual round trips and seek
  behavior against the CPU implementation; a different valid encoding need
  not produce identical compressed bytes.
- Measure compression size and encode/decode performance on representative and
  held-out inputs. Distinguish device execution from transfers, setup, and
  end-to-end latency, and report hardware and workload alongside results.
- On this Linux workstation, the canonical checkout is
  `/home/hailey/AI/FluxSplat` and its GPU coordinator project ID is `fluxsplat`.
  Use the `gpu-coordinator-client` skill for GPU work: request and validate a
  current lease for this project before use, revalidate as required while
  running, and withdraw when finished. Registration alone is not a lease. Do
  not borrow another project's identity or change coordinator priorities.
- Use focused, meaningful acceptance evidence. Keep local datasets and generated
  outputs out of Git, preserve unrelated work, and follow the global sentinel
  and tracker rules. An absent tracker is not authorization to initialize one.
