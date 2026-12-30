"""Lazy loader for the architecture-keyed CTA histogram/admission extension."""

from __future__ import annotations

import functools
import os

import torch
from torch.utils.cpp_extension import CUDA_HOME, load


def _cuda_arch_flag() -> str:
    """Compile for the active device instead of assuming Hopper.

    The histogram kernels themselves are ordinary CUDA C++, but `sm_90a` and
    `sm_120a` are architecture-specific targets and cannot be carried from the
    H200 build to RTX PRO Blackwell.
    """
    major, minor = torch.cuda.get_device_capability()
    if major >= 12:
        return "-arch=sm_120a"
    if major == 9:
        return "-arch=sm_90a"
    return f"-arch=sm_{major}{minor}"


def _cuda_include_paths() -> list[str]:
    # Headers must come from the compiler's toolkit; mixing a Conda CUDA 12
    # compiler with a host CUDA 13 include directory is not a portable build.
    toolkit = os.environ.get("CUDA_HOME") or CUDA_HOME
    if not toolkit:
        return []
    candidates = [os.path.join(toolkit, "include"),
                  os.path.join(toolkit, "targets/x86_64-linux/include")]
    return [path for path in candidates if os.path.isdir(path)]


@functools.lru_cache(maxsize=1)
def _extension():
    root = os.path.join(os.path.dirname(__file__), "csrc")
    major, minor = torch.cuda.get_device_capability()
    return load(
        f"osr_weighted_histogram_sm{major}{minor}",
        sources=[
            os.path.join(root, "weighted_histogram.cpp"),
            os.path.join(root, "weighted_histogram.cu"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", _cuda_arch_flag()],
        extra_include_paths=_cuda_include_paths(),
        verbose=False,
    )


def fused_factorized_dispersion_maxchannel_route(
    combined_mean: torch.Tensor,
    combined_variance: torch.Tensor,
    lower_lse: torch.Tensor,
    anchor_norm: torch.Tensor,
    u_norm: torch.Tensor,
    moment_lambda: torch.Tensor,
    log_counts: torch.Tensor,
    block_channel: torch.Tensor,
    *,
    scale: float,
    tau: float,
    kappa_logit: float,
    mass_guard_gamma: float,
    query_blocks: int,
    heads: int,
    factorized_rows: int,
    use_dispersion: bool,
) -> torch.Tensor:
    """Scalar max(global, source) ECR with in-CTA histogram admission."""
    return _extension().fused_factorized_dispersion_maxchannel_route(
        combined_mean,
        combined_variance,
        lower_lse,
        anchor_norm,
        u_norm,
        moment_lambda,
        log_counts,
        block_channel,
        float(scale),
        float(tau),
        float(kappa_logit),
        float(mass_guard_gamma),
        int(query_blocks),
        int(heads),
        int(factorized_rows),
        int(os.getenv("OSR_EXEC_CUDA_ADMISSION_THREADS", "128")),
        bool(use_dispersion),
    )
