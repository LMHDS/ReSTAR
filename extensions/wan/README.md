# Optional Wan2.2 extension

This extension applies OSR to **Wan2.2-T2V-A14B BF16 self-attention on SM90**.
The main ResAR method and InfinityStar entry point work independently
of this directory. Wan's diffusion attention has no persistent history consumer
in this integration, so RIQ is not exposed here.

## Set up

Run these commands from the repository root. Use a separate environment from
InfinityStar because the model dependencies differ.

```bash
bash deploy/setup.sh --arch sm90 --model wan --python python3.10 \
  --venv "$HOME/venvs/resar-wan"
source "$HOME/venvs/resar-wan/bin/activate"
python -m extensions.wan.setup_model --output third_party/wan
python -m extensions.wan.download_weights --output /path/to/wan-weights
```

The upstream source is pinned in [`upstream.json`](upstream.json). An existing
checkout can be checked with `python -m extensions.wan.setup_model --check-only
--output /path/to/Wan2.2`. Generation rejects a dirty or mismatched upstream.

## Generate

```bash
bash deploy/sm90/run.sh python -m extensions.wan.generate \
  --method osr --weights-dir /path/to/wan-weights \
  --prompt 'A dog runs through a meadow.' --output outputs/wan_osr.mp4 \
  --warmup 1
```

Use `--method dense` for the native dense backend. The default configuration is
832×480, 81 frames, 40 steps, shift 12, one GPU, and one sample per CFG forward.
The adapter preserves projection, normalization, RoPE, cross-attention, scheduler
and VAE behavior. Only self-attention is dispatched to the selected backend.

For native 720p/50-step generation, add `--size 1280x720 --steps 50 --shift 5`.
Use a suitable explicit `--tau` and optional `--dense-steps` / `--dense-layers`:
the historical 480p threshold does not prescribe the density or quality of a new
prompt or resolution.

`--osr-implementation legacy` remains the default. `wan-b1-sm90-v1` and
`wan-b1-sm90-v2` retain the optional Wan-specific preparation/layout/executor
optimizations; they are implementation variants, not a new OSR selection method.
They keep per-forward routing and do not reuse routes or KV between diffusion
steps. Full-trajectory quality equivalence of the optimized variants is not
established, so they remain opt-in.

## Checks

```bash
python -m unittest discover -s extensions/wan/tests -p test_extension.py
bash deploy/sm90/run.sh python -m extensions.wan.check \
  --wan-upstream third_party/wan --output /tmp/wan-check.json
bash deploy/sm90/run.sh python -m extensions.wan.tests.test_wan_selector_v1
bash deploy/sm90/run.sh python -m extensions.wan.tests.test_wan_kernel_v2
```

The first command is CPU-only. The second checks upstream attention integration
on CUDA. The last two check numerical agreement and dense fallback behavior on
synthetic inputs, including a partial final block. All three GPU checks run
without model weights or saved experiment data.

The native adapter's timing covers text encoding, diffusion and VAE decoding,
excluding checkpoint loading and video export. Compare runs under the same
pipeline, scheduler, input and seed.
