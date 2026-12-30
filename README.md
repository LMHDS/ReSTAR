<h1 align="center">ResAR: Efficient Residual-Centric Inference for Spacetime Autoregressive Video Generation</h1>

<p align="center">
  <!-- When the preprint is available, replace the next badge with
  <a href="https://arxiv.org/abs/ARXIV_ID"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b" alt="Paper on arXiv"></a>
  -->
  <img src="https://img.shields.io/badge/arXiv-coming_soon-b31b1b" alt="arXiv coming soon">
  <a href="https://github.com/LMHDS/ResAR"><img src="https://img.shields.io/badge/Code-GitHub-f6c344" alt="ResAR on GitHub"></a>
</p>

<p align="center">
  <a href="#setup">Setup</a> · <a href="#quick-start">Quick start</a> · <a href="#method">Method</a> · <a href="docs/reproducibility.md">Reproduction guide</a>
</p>

<p align="center">
  <img src="docs/assets/method.png" width="100%" alt="InfinityStar's spacetime attention pattern and ResAR's joint design for history compression, block selection and pooled correction">
</p>

**ResAR** accelerates text-to-video and image-to-video generation with [InfinityStar](https://github.com/FoundationVision/InfinityStar). It keeps the original checkpoints, token grid and generation schedule.

A pooled summary already recovers part of an attention block's contribution. ResAR uses the residual left after this correction to guide two decisions.

- **Which blocks need full attention?** Output-Sensitive Routing (OSR) spends token-level computation where pooling would leave the largest estimated errors.
- **What should the cache preserve?** Residual-Interaction Quantization (RIQ) compresses history to INT2 codes while retaining block statistics and fitting the key–value interactions needed for correction.

## 🔥 News

- [2026/12/29] **Code released.**
- [2026/12/16] **ICLR 2027** · ResAR has been accepted.

<a id="setup"></a>
## ⚙️ Setup

The commands below target a single NVIDIA H200 (SM90), Python 3.10 and the CUDA 12.8 toolkit. Run them from the repository root.

```bash
git clone https://github.com/LMHDS/ResAR.git
cd ResAR
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"

bash deploy/setup.sh --arch sm90 --model infinitystar \
  --python python3.10 --venv "$HOME/venvs/resar"
source "$HOME/venvs/resar/bin/activate"
```

For SM120, choose `--arch sm120` at setup and use `deploy/sm120/run.sh` below. Each profile has its own dependencies. Add `--print-plan` to inspect the setup before installing.

<a id="quick-start"></a>
## 🚀 Quick start

### Generate a 720p clip with OSR

Download the [official weights](https://huggingface.co/FoundationVision/InfinityStar) at the revision pinned by the downloader. The 720p preset generates 5 seconds of video.

```bash
export WEIGHTS="$HOME/weights/InfinityStar"
python tools/download_weights.py --resolution 720p --output "$WEIGHTS"

bash deploy/sm90/run.sh python tools/generate.py \
  --method osr --resolution 720p --weights-dir "$WEIGHTS" \
  --prompt "A red canoe glides across a misty lake at sunrise." \
  --seed 42 --output outputs/canoe_osr.mp4
```

### Generate a longer clip with OSR + RIQ

The 480p preset uses a separate checkpoint and generates 10 seconds of video. The same weights directory can hold both checkpoints.

```bash
python tools/download_weights.py --resolution 480p --output "$WEIGHTS"

bash deploy/sm90/run.sh python tools/generate.py \
  --method osr_riq --resolution 480p --weights-dir "$WEIGHTS" \
  --prompt "A red canoe glides across a misty lake at sunrise." \
  --seed 42 --output outputs/canoe_osr_riq.mp4
```

For **image-to-video**, add `--image /path/to/first_frame.png` to either generation command. Each run writes an MP4 and a JSON file with the configuration, synchronized latency and peak allocated GPU memory.

For a **paired comparison**, repeat one command with `--method dense` and a different output filename. Keep the resolution, prompt, image and seed fixed. The two examples above use different workloads. See the [timing protocol](docs/reproducibility.md) for the baseline definition.

<a id="method"></a>
## 🧩 How ResAR works

1. **Estimate the residual.** The [OSR selector](restar_kernels/attention/output_risk_dispersion.py) combines query statistics with block-level key–value moments. Its score estimates the risk of replacing token attention with pooled correction.
2. **Route and correct.** [Routing](restar/runtime/osr_route.py) allocates a budget across current and historical tokens. [Source attention](restar/runtime/source_sparse_attention.py) combines exact attention on selected blocks with pooled contributions from omitted blocks under a shared normalization.
3. **Compress history.** The [RIQ codec](restar/riq/codec.py) keeps original block means and routing statistics, restores value residual magnitude and fits key scales using the cached key–value interactions. It needs no future queries.
4. **Execute the kernels.** The [SM90 implementation](restar_kernels/attention/sm90/riq_mainloop.py) fuses history decoding with attention for supported shapes. SM120 uses staged decoding.

The [InfinityStar presets](models/infinitystar/configs) use 64-token blocks, an OSR omission budget of 1.6 and an RIQ regularization weight of 1. The optional `osr_fp8` preset uses FP8 feed-forward layers on SM90 at 720p and requires Transformer Engine. See [InfinityStar setup notes](models/infinitystar/README.md).

## 🔌 Optional Wan2.2 extension

The [Wan2.2-T2V-A14B adapter](extensions/wan/README.md) applies OSR to diffusion self-attention on SM90. It has its own environment and entry point. RIQ targets the persistent history in InfinityStar.

## 🧪 Validation

Run `python tools/check_release.py` without a GPU or checkpoints to check the source and presets. The [reproduction guide](docs/reproducibility.md) lists the CPU tests and the requirements for GPU checks.

# Citation & Acknowledgement

If you find ResAR useful in your research, please cite our paper.

```bibtex
@inproceedings{li2027resar,
  title     = {{ResAR}: Efficient Residual-Centric Inference for Spacetime Autoregressive Video Generation},
  author    = {Li, Minghe and Sui, Yang and Jin, Xiao and Cheng, Yu and Yuan, Bo},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

Original ResAR code is licensed under the [Apache License, Version 2.0](LICENSE). Third-party components retain their own licenses. See [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md) for details.

Our release code is developed based on [InfinityStar](https://github.com/FoundationVision/InfinityStar) and [Sol-Attention (Sana)](https://github.com/NVlabs/Sana), with components from [FlashAttention](https://github.com/Dao-AILab/flash-attention), [CUTLASS](https://github.com/NVIDIA/cutlass) and [cuDNN Frontend](https://github.com/NVIDIA/cudnn-frontend).
