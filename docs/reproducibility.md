# Reproducing an InfinityStar run

## Choose one workload

Use the [quick start](../README.md#quick-start) to install the appropriate GPU profile and download the official weights. The entry point selects InfinityStar by default. The [Wan extension](../extensions/wan/README.md) runs separately.

| Preset | Schedule at 16 fps | History | GPU profile |
| --- | --- | --- | --- |
| `dense` | 720p for 5 s or 480p for 10 s | BF16 | SM90, SM120 |
| `osr` | 720p for 5 s or 480p for 10 s | BF16 | SM90, SM120 |
| `osr_riq` | 480p for 10 s | INT2 codes and block statistics | SM90, SM120 |
| `osr_fp8` | 720p for 5 s | BF16 with FP8 feed-forward layers | SM90 with Transformer Engine |

The 720p and 480p schedules generate 81 and 161 frames respectively, including the initial frame. Add the same `--image` to each command for image-to-video.

## Compare methods on one input

Run the following in the activated SM90 environment. Change `WEIGHTS` if you installed the checkpoints elsewhere.

```bash
export WEIGHTS="$HOME/weights/InfinityStar"
python tools/download_weights.py --resolution 480p --output "$WEIGHTS" --check-only
for method in dense osr osr_riq; do
  bash deploy/sm90/run.sh python tools/generate.py \
    --method "$method" --resolution 480p --weights-dir "$WEIGHTS" \
    --seed 42 --prompt "A red canoe glides across a misty lake at sunrise." \
    --warmup 1 --repeats 3 --output "outputs/480p_$method.mp4"
done
```

The JSON file next to each MP4 records `latency_seconds`, `mean_latency_seconds`, `peak_allocated_bytes`, the seed, the generation schedule and the runtime. Divide the dense mean by the method mean to calculate a speedup for this input. Compare OSR and OSR + RIQ at 480p to isolate the incremental cost of the compressed cache.

- **Timing.** The default run uses one warm-up and one measured request at the full generation shape. The example above measures three requests after warm-up. Synchronized request time includes text or image encoding, autoregressive generation, cache operations and VAE decoding. Checkpoint loading, file export and evaluation are excluded.
- **Baseline.** The local `dense` preset shares system optimizations with the accelerated paths. The paper uses the native dense implementation as its reference. Label the baseline when reporting a speedup.
- **Memory.** Peak allocated GPU memory covers the full request, including the autoregressive loop and VAE decoding. It includes model and intermediate tensors. It measures a different quantity from the bytes retained in the history cache.

## Validation

The following checks require only Python 3.10 or 3.11. They cover configuration, module selection, the single-rank VAE path and the Wan extension boundary.

```bash
python tools/check_release.py
python -m unittest discover -s tests -p test_model_registry.py
python -m unittest discover -s tests -p test_runtime_selection.py
python -m unittest discover -s tests -p test_vae_gather.py
python -m unittest discover -s tests -p test_impl_isolation.py
python -m unittest discover -s extensions/wan/tests -p test_extension.py
```

With PyTorch and Gloo installed, run `python tests/test_vae_distributed.py` to exercise equal, uneven and empty shards across two CPU processes. The VAE uses native PyTorch collectives for multi-rank inference. A single rank returns its local tensor directly. Training through the distributed gather is unsupported.

CUDA checks under [tests](../tests) exercise attention and cache kernels on compatible hardware. The CPU checks do not measure generation quality or GPU performance.
