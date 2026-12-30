# Third-party notices

ReSTAR contributors modified this notice and the
[Sol-Attention implementation](https://github.com/NVlabs/Sana/tree/b30ac31379fadff3cc278ba05b97b9bae7e058a7/techniques/sparse_backends/sol_attn)
for the ReSTAR package layout, OSR routing and RIQ execution.
The [project notices](../../THIRD_PARTY_NOTICES.md) link the license texts.
The [NOTICE](../../NOTICE) file includes NVIDIA's cuDNN Frontend notice.

The files under `restar_kernels/attention/_vendor/flash_attn/cute/` and portions of the SM90
implementation derive from the FlashAttention project. Its
BSD-3-Clause license is included at
`LICENSES/LICENSE.flash-attention`.

The runtime also depends on NVIDIA CUTLASS / CuTe DSL, cuda-python, PyTorch,
and Triton. Those dependencies are not redistributed by this repository and
remain subject to their respective licenses.

The SM120 warp-MMA/TMA execution skeleton and online-softmax helpers are
adapted from NVIDIA cuDNN Frontend's block-sparse-attention reference at commit
`74785165de2da954a2c879a5e3e6f95411c2292d`. That source is licensed under the
Apache License 2.0; adapted files retain the corresponding SPDX header.
