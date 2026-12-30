# InfinityStar integration

This is the default model integration for ResAR. The model, video VAE,
scale schedules and T2V/I2V pipeline are included here. Shared OSR and RIQ code
lives in `restar/`; GPU execution lives in `restar_kernels/`.
The root `infinity` namespace preserves the model's import ABI.

The [main README](../../README.md) gives installation and generation commands.
`python tools/generate.py` selects InfinityStar by default; explicit
`--model infinitystar` remains supported. No optional extension is imported by
this entry point.

## Presets

- `dense`: all native visible interactions, with the shared system engine.
- `osr`: corrected sparse attention; 720p/5s or 480p/10s schedules.
- `osr_riq`: 480p/10s OSR with INT2 history and interaction fitting, lambda=1.
- `osr_fp8`: optional SM90-only 720p/5s OSR with FP8 FFNs and BF16 KV.

The FP8 path needs Transformer Engine and matching CUDA/cuBLAS libraries.
`tools/run_h200_sm90.sh` retains the H200 runtime-preload launcher for deployments
using that optional backend. It is separate from the standard OSR/RIQ setup.

SM90 implements fused RIQ/OSR execution; SM120 uses a staged decode path. Explicit
architecture mismatches fail before kernel execution.

## Inputs and timing

720p and 480p use different official checkpoints and scale ladders. The CLI fixes
720p to 5 seconds and 480p to 10 seconds at 16 fps. Add `--image` for I2V, keep
`--seed` fixed for paired comparisons, and use the same method-independent input.

Generation defaults to one full-shape warm-up. GPU-synchronized request timing
covers conditioning, autoregressive generation and VAE decoding; it excludes
model loading, file export and evaluation. `--repeats` controls measured repeats.
The JSON sidecar records configuration, timing, memory and runtime information.

The `dense` preset in this portable implementation includes system optimizations.
Its timings should be compared with the other methods in the same checkout.
