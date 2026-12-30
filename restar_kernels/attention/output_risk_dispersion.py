"""Kernel-oriented R1 query-dispersion selector primitives."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .output_risk_long import prepare_flash_residual_context


@triton.jit
def _query_mean_variance_kernel(
    q,
    mean_out,
    variance_out,
    tokens,
    BLOCKS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
):
    route = tl.program_id(0)
    query_block = route % BLOCKS
    batch_head = route // BLOCKS
    batch = batch_head // HEADS
    head = batch_head - batch * HEADS
    rows = tl.arange(0, 64)
    dims = tl.arange(0, DIM)
    token = query_block * 64 + rows
    valid = token < tokens
    offsets = (
        ((batch * tokens + token[:, None]) * HEADS + head) * DIM
        + dims[None, :]
    )
    values = tl.load(q + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    count = tl.sum(valid.to(tl.float32), axis=0)
    mean = tl.sum(values, axis=0) / count
    second = tl.sum(values * values, axis=0) / count
    variance = tl.maximum(second - mean * mean, 0.0)
    output = (batch_head * BLOCKS + query_block) * DIM + dims
    tl.store(mean_out + output, mean)
    tl.store(variance_out + output, variance)


def query_mean_variance(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce contiguous BTHD queries into FP32 [B,H,Q,D] statistics."""

    if q.ndim != 4 or not q.is_contiguous():
        raise ValueError("q must be contiguous BTHD")
    batch, tokens, heads, dim = q.shape
    if dim != 128:
        raise ValueError("the first dispersion kernel requires D=128")
    blocks = math.ceil(tokens / 64)
    mean = torch.empty((batch, heads, blocks, dim), device=q.device, dtype=torch.float32)
    variance = torch.empty_like(mean)
    _query_mean_variance_kernel[(batch * heads * blocks,)](
        q,
        mean,
        variance,
        tokens,
        BLOCKS=blocks,
        HEADS=heads,
        DIM=dim,
        num_warps=8,
        num_stages=1,
    )
    counts = torch.full((blocks,), 64.0, device=q.device, dtype=torch.float32)
    counts[-1] = tokens - (blocks - 1) * 64
    return mean, variance, counts


@triton.jit
def _cfg_transpose_query_stats_kernel(
    q,
    q_bthd,
    mean_out,
    variance_out,
    tokens,
    stride_qb,
    stride_qh,
    stride_qt,
    stride_qd,
    BLOCKS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
):
    """Transpose a two-way CFG query and form its shared block statistics.

    The production selector needs both the contiguous BTHD tensor consumed by
    the sparse executor and one query distribution shared by the two CFG
    halves.  Computing them in one pass removes the previous full-tensor
    transpose followed by a second read for query statistics.
    """
    route = tl.program_id(0)
    query_block = route % BLOCKS
    head = route // BLOCKS
    rows = tl.arange(0, 64)
    dims = tl.arange(0, DIM)
    token = query_block * 64 + rows
    valid = token < tokens

    input0 = (head * stride_qh + token[:, None] * stride_qt
              + dims[None, :] * stride_qd)
    input1 = (stride_qb + head * stride_qh + token[:, None] * stride_qt
              + dims[None, :] * stride_qd)
    value0 = tl.load(q + input0, mask=valid[:, None], other=0.0)
    value1 = tl.load(q + input1, mask=valid[:, None], other=0.0)

    output0 = ((token[:, None] * HEADS + head) * DIM + dims[None, :])
    output1 = ((((tokens + token[:, None]) * HEADS + head) * DIM)
               + dims[None, :])
    tl.store(q_bthd + output0, value0, mask=valid[:, None])
    tl.store(q_bthd + output1, value1, mask=valid[:, None])

    value0f = value0.to(tl.float32)
    value1f = value1.to(tl.float32)
    count = tl.sum(valid.to(tl.float32), axis=0)
    mean0 = tl.sum(value0f, axis=0) / count
    mean1 = tl.sum(value1f, axis=0) / count
    second0 = tl.sum(value0f * value0f, axis=0) / count
    second1 = tl.sum(value1f * value1f, axis=0) / count
    variance0 = tl.maximum(second0 - mean0 * mean0, 0.0)
    variance1 = tl.maximum(second1 - mean1 * mean1, 0.0)
    shared_mean = 0.5 * (mean0 + mean1)
    shared_variance = 0.5 * (
        variance0 + (mean0 - shared_mean) * (mean0 - shared_mean)
        + variance1 + (mean1 - shared_mean) * (mean1 - shared_mean)
    )
    stats_output = (head * BLOCKS + query_block) * DIM + dims
    tl.store(mean_out + stats_output, shared_mean)
    tl.store(variance_out + stats_output, shared_variance)


def query_mean_variance_cfg_transpose(
    q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return BTHD queries plus BF16 shared CFG block mean/variance.

    ``q`` is the model-native strided ``[2,H,T,D]`` view.  The BF16
    statistics are numerically equivalent to the old FP32 per-CFG reduction,
    shared-FP32 combination, and final BF16 casts used by the selector GEMMs.
    """
    if q.ndim != 4:
        raise ValueError("q must be BHLD")
    batch, heads, tokens, dim = q.shape
    if batch != 2 or dim != 128:
        raise ValueError("the fused production path requires B=2 and D=128")
    blocks = math.ceil(tokens / 64)
    q_bthd = torch.empty(
        (batch, tokens, heads, dim), device=q.device, dtype=q.dtype)
    mean = torch.empty(
        (1, heads, blocks, dim), device=q.device, dtype=torch.bfloat16)
    variance = torch.empty_like(mean)
    _cfg_transpose_query_stats_kernel[(heads * blocks,)](
        q, q_bthd, mean, variance, tokens,
        stride_qb=q.stride(0), stride_qh=q.stride(1),
        stride_qt=q.stride(2), stride_qd=q.stride(3),
        BLOCKS=blocks, HEADS=heads, DIM=dim,
        num_warps=8, num_stages=1,
    )
    return q_bthd, mean, variance


@triton.jit
def _cfg_query_stats_bthd_kernel(
    q,
    mean_out,
    variance_out,
    tokens,
    BLOCKS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
):
    """Form shared CFG statistics from an already-contiguous BTHD query.

    The model projection is natively BTHD.  The older OSR hand-off first made
    a BHLD view and then copied the complete tensor back to BTHD while forming
    these statistics.  Reading the projection buffer in place removes that
    round trip without changing the reduction or selector arithmetic.
    """
    route = tl.program_id(0)
    query_block = route % BLOCKS
    head = route // BLOCKS
    rows = tl.arange(0, 64)
    dims = tl.arange(0, DIM)
    token = query_block * 64 + rows
    valid = token < tokens

    input0 = ((token[:, None] * HEADS + head) * DIM + dims[None, :])
    input1 = ((((tokens + token[:, None]) * HEADS + head) * DIM)
              + dims[None, :])
    value0 = tl.load(q + input0, mask=valid[:, None], other=0.0)
    value1 = tl.load(q + input1, mask=valid[:, None], other=0.0)

    value0f = value0.to(tl.float32)
    value1f = value1.to(tl.float32)
    count = tl.sum(valid.to(tl.float32), axis=0)
    mean0 = tl.sum(value0f, axis=0) / count
    mean1 = tl.sum(value1f, axis=0) / count
    second0 = tl.sum(value0f * value0f, axis=0) / count
    second1 = tl.sum(value1f * value1f, axis=0) / count
    variance0 = tl.maximum(second0 - mean0 * mean0, 0.0)
    variance1 = tl.maximum(second1 - mean1 * mean1, 0.0)
    shared_mean = 0.5 * (mean0 + mean1)
    shared_variance = 0.5 * (
        variance0 + (mean0 - shared_mean) * (mean0 - shared_mean)
        + variance1 + (mean1 - shared_mean) * (mean1 - shared_mean)
    )
    stats_output = route * DIM + dims
    tl.store(mean_out + stats_output, shared_mean)
    tl.store(variance_out + stats_output, shared_variance)


def query_mean_variance_cfg_bthd(
    q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return shared CFG block statistics without copying a BTHD query."""
    if q.ndim != 4 or not q.is_contiguous():
        raise ValueError("q must be contiguous BTHD")
    batch, tokens, heads, dim = q.shape
    if batch != 2 or dim != 128:
        raise ValueError("the fused production path requires B=2 and D=128")
    blocks = math.ceil(tokens / 64)
    mean = torch.empty(
        (1, heads, blocks, dim), device=q.device, dtype=torch.bfloat16)
    variance = torch.empty_like(mean)
    _cfg_query_stats_bthd_kernel[(heads * blocks,)](
        q, mean, variance, tokens,
        BLOCKS=blocks, HEADS=heads, DIM=dim,
        num_warps=8, num_stages=1,
    )
    return mean, variance


@triton.jit
def _factorized_lower_lse_kernel(
    combined_mean, combined_variance, log_counts, block_channel, lower_lse,
    scale, kappa_logit,
    ROWS: tl.constexpr, N: tl.constexpr, C: tl.constexpr,
    BLOCK_N: tl.constexpr, USE_DISPERSION: tl.constexpr,
):
    pid = tl.program_id(0)
    channel = pid % C
    row = pid // C
    running_max = tl.full((), -float("inf"), tl.float32)
    running_sum = tl.zeros((), tl.float32)
    for start in tl.range(0, N, BLOCK_N):
        block = start + tl.arange(0, BLOCK_N)
        valid = block < N
        owner = tl.load(block_channel + block, mask=valid, other=0)
        in_channel = valid & ((channel == 0) | (owner == channel))
        mean_logit = tl.load(
            combined_mean + row * (2 * N) + block,
            mask=in_channel, other=0.0).to(tl.float32) * scale
        mean_logit += tl.load(log_counts + block, mask=in_channel, other=0.0)
        if USE_DISPERSION:
            variance_logit = tl.load(
                combined_variance + row * (2 * N) + block,
                mask=in_channel, other=0.0).to(tl.float32)
            value = mean_logit - kappa_logit * tl.sqrt(
                tl.maximum(variance_logit, 0.0)) * scale
        else:
            value = mean_logit
        value = tl.where(in_channel, value, -float("inf"))
        tile_max = tl.max(value, axis=0)
        has_value = tl.sum(in_channel.to(tl.int32), axis=0) > 0
        new_max = tl.where(has_value, tl.maximum(running_max, tile_max),
                           running_max)
        # A conditional source can start many tiles into the joint KV space.
        # Empty leading tiles have running_max == tile_max == -inf; evaluating
        # exp(-inf - -inf) would poison the channel with NaN permanently.
        old_scale = tl.where(
            has_value, tl.exp(running_max - new_max), 1.0)
        tile_sum = tl.sum(
            tl.where(in_channel, tl.exp(value - new_max), 0.0), axis=0)
        running_sum = running_sum * old_scale + tile_sum
        running_max = new_max
    tl.store(lower_lse + row * C + channel,
             running_max + tl.log(running_sum))

def dispersion_residual_factorized_cost(
    q_mean: torch.Tensor,
    q_variance: torch.Tensor,
    key_mean: torch.Tensor,
    value_mean: torch.Tensor,
    moment_w: torch.Tensor,
    u_norm: torch.Tensor,
    moment_lambda: torch.Tensor,
    log_counts: torch.Tensor,
    block_channel: torch.Tensor,
    *,
    channel_ranges,
    scale: float,
    tau: float,
    kappa_logit: float,
    mass_guard_gamma: float,
) -> torch.Tensor:
    """Return packed exact-block masks from global and per-source residual costs."""
    batch, heads, query_blocks, dim = q_mean.shape
    blocks = key_mean.shape[-2]
    if block_channel.shape != (blocks,):
        raise ValueError("block_channel must have one entry per KV block")
    # InfinityStar sources occupy contiguous block ranges.  Supplying those
    # ranges avoids three GPU->CPU shape synchronizations (max/item and dynamic
    # nonzero outputs) and replaces index_select copies with zero-copy slices.
    channels = len(channel_ranges) + 1
    if channels < 2:
        raise ValueError("OSR requires an eligible visual source")
    kv_heads = key_mean.shape[1]
    if heads % kv_heads:
        raise ValueError(
            f"query heads ({heads}) must be divisible by KV heads ({kv_heads})")
    gqa_repeats = heads // kv_heads

    def gqa_matmul(query, matrix):
        """Head-grouped GEMM without materialising repeated KV matrices."""
        if gqa_repeats == 1:
            return torch.matmul(query, matrix)
        width = matrix.shape[-1]
        return torch.matmul(
            query.reshape(batch, kv_heads, gqa_repeats, query_blocks, dim),
            matrix.unsqueeze(2),
        ).reshape(batch, heads, query_blocks, width)


    key_aug, value_aug, key_moment = prepare_flash_residual_context(
        key_mean, value_mean, moment_w, log_counts, scale=scale)
    q_bf16 = q_mean.to(torch.bfloat16)
    q_aug = torch.nn.functional.pad(q_bf16, (0, 8))
    q_aug[..., dim] = 1.0

    def anchor(ka, va):
        result = torch.ops.aten._scaled_dot_product_flash_attention(
            q_aug, ka, va, 0.0, False, False, scale=float(scale))[0]
        return torch.linalg.vector_norm(
            result[..., :dim].float(), dim=-1).clamp_min_(1.0e-6)

    anchors = [anchor(key_aug, value_aug)]
    for start, end in channel_ranges:
        key_part = key_mean[..., start:end, :]
        value_part = value_mean[..., start:end, :]
        moment_part = moment_w[..., start:end, :]
        count_part = log_counts[start:end]
        ka, va, _ = prepare_flash_residual_context(
            key_part, value_part, moment_part, count_part, scale=scale)
        anchors.append(anchor(ka, va))
    anchor_norm = torch.stack(anchors, dim=-1).contiguous()

    combined_mean = gqa_matmul(q_bf16, key_moment)
    squared_matrix = torch.cat((
        key_mean.float().square().transpose(-1, -2),
        moment_w.float().square().transpose(-1, -2),
    ), dim=-1).to(torch.bfloat16).contiguous()
    combined_variance = gqa_matmul(q_variance.to(torch.bfloat16), squared_matrix)
    rows = batch * heads * query_blocks
    lower_lse = torch.empty(
        (rows, channels), device=q_mean.device, dtype=torch.float32)
    _factorized_lower_lse_kernel[(rows * channels,)](
        combined_mean, combined_variance, log_counts,
        block_channel.contiguous(), lower_lse,
        float(scale), float(kappa_logit),
        ROWS=rows, N=blocks, C=channels, BLOCK_N=128,
        USE_DISPERSION=True, num_warps=4, num_stages=1)

    from .cuda_histogram import fused_factorized_dispersion_maxchannel_route
    return fused_factorized_dispersion_maxchannel_route(
        combined_mean.contiguous(), combined_variance.contiguous(), lower_lse,
        anchor_norm.reshape(rows, channels), u_norm.contiguous(),
        moment_lambda.contiguous(), log_counts.contiguous(), block_channel.contiguous(),
        scale=float(scale), tau=float(tau), kappa_logit=float(kappa_logit),
        mass_guard_gamma=float(mass_guard_gamma), query_blocks=query_blocks,
        heads=heads, factorized_rows=channels, use_dispersion=True)
