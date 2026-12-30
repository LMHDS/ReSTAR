# Third-party code and attribution

The [Apache License, Version 2.0](LICENSE) covers original ReSTAR code. Third-party code retains its own terms, including the notices in individual source files. The [NOTICE](NOTICE) file collects the upstream attributions for this distribution.

## InfinityStar

[FoundationVision/InfinityStar](https://github.com/FoundationVision/InfinityStar) provides the model, video VAE, schedules and inference pipeline under the [MIT License](LICENSES/InfinityStar-MIT.txt). See [the InfinityStar integration](models/infinitystar/). ReSTAR adds sparse routing, history compression and inference kernels. The VAE uses native PyTorch collectives for inference.

Two upstream routines in the video VAE carry additional attributions.

- The `normal_kl` function in [commitments.py](models/infinitystar/infinity/models/videovae/modules/commitments.py) comes from [OpenAI guided-diffusion](https://github.com/openai/guided-diffusion/blob/27c20a8fab9cb472df5d6bdd6c8d11c8f430b924/guided_diffusion/losses.py#L12) under the [MIT License](LICENSES/guided-diffusion-MIT.txt).
- The `RMSNorm` class in [normalization_wan.py](models/infinitystar/infinity/models/videovae/modules/normalization_wan.py) adapts [Transformers' LlamaRMSNorm](https://github.com/huggingface/transformers/blob/2f12e408225b1ebceb0d2f701ce419d46678dc31/src/transformers/models/llama/modeling_llama.py#L76) under [Apache-2.0](LICENSE). The upstream implementation credits EleutherAI and the Hugging Face team. This variant supports slicing the normalization weights.

## Attention kernels

| Component | Use in ReSTAR | License |
| --- | --- | --- |
| [Sol-Attention in NVlabs/Sana](https://github.com/NVlabs/Sana/tree/b30ac31379fadff3cc278ba05b97b9bae7e058a7/techniques/sparse_backends/sol_attn) | Attention interface, preprocessing, selection helpers and architecture-specific execution. ReSTAR adds explicit OSR routes, source-aware correction and RIQ decoding. | [Apache-2.0](LICENSES/Sana-Apache-2.0.txt) under the [Sol-Engine license declaration](https://github.com/NVlabs/Sana/blob/b30ac31379fadff3cc278ba05b97b9bae7e058a7/README.md#-license) |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Vendored CuTe helpers, parts of the SM90 implementation and the SM90 RIQ mainloop. The original copyright headers and [upstream authorship record](https://github.com/Dao-AILab/flash-attention/blob/main/AUTHORS) apply. | [BSD-3-Clause](LICENSES/LICENSE.flash-attention) |
| [NVIDIA cuDNN Frontend](https://github.com/NVIDIA/cudnn-frontend/blob/74785165de2da954a2c879a5e3e6f95411c2292d/python/cudnn/block_sparse_attention/csrc/fwd/sm120_blk64/bsa_fwd_sm120.py) | The SM120 implementation adapts the warp-MMA/TMA execution structure and online softmax helpers from the block-sparse forward kernel. | [Apache-2.0](LICENSE) for the referenced source file, with its [upstream NOTICE](NOTICE) |

The [kernel notices](restar_kernels/attention/THIRD_PARTY_NOTICES.md) provide additional implementation details. The linked Sol-Attention revision is the comparison reference for the modified files.

## External dependencies and model weights

PyTorch, Triton, CUDA, CUTLASS/CuTe DSL, FlashInfer and other separately installed dependencies retain their own licenses. The optional [Wan2.2 adapter](extensions/wan/) fetches the [upstream source](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/LICENSE.txt) at the revision in [upstream.json](extensions/wan/upstream.json). The Wan2.2 source is licensed under Apache-2.0.

Model checkpoints are downloaded separately. Consult the [InfinityStar](https://huggingface.co/FoundationVision/InfinityStar) and [Wan2.2](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B) model cards for the applicable terms. The ReSTAR code license does not grant rights to the model weights.
