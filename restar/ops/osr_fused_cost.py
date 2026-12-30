"""Pool source K/V and estimate rank-one residual moments in one pass."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

EPS = 1e-6


@triton.jit
def _source_pool_rank1_kernel(
    k, v, k_mean_out, v_mean_out, w_out, u_out, lam_out,
    tokens,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    B: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    NB, BLOCK: tl.constexpr,
):
    """Pool CFG batches and build the exact rank-1 summary without dk/dv.

    NB and tensor strides are runtime values on purpose. Prompt-dependent text
    lengths and allocator-dependent cache layouts used to create new Triton
    specializations during measured inference (two ~0.9 s JIT stalls in a
    three-prompt H200 run), even though they only affect addressing. B/H/D and
    BLOCK remain compile-time constants, preserving the reduction structure.
    """
    block = tl.program_id(0)
    head = tl.program_id(1)
    rows = tl.arange(0, BLOCK)
    dims = tl.arange(0, D)
    token = block * BLOCK + rows
    valid = token < tokens
    count_one = tl.sum(valid.to(tl.float32), axis=0)
    count = count_one * B

    k_sum = tl.zeros((D,), tl.float32)
    v_sum = tl.zeros((D,), tl.float32)
    for batch in tl.static_range(0, B):
        ko = (batch * stride_kb + head * stride_kh
              + token[:, None] * stride_kt + dims[None, :] * stride_kd)
        vo = (batch * stride_vb + head * stride_vh
              + token[:, None] * stride_vt + dims[None, :] * stride_vd)
        kval = tl.load(k + ko, mask=valid[:, None], other=0.0).to(tl.float32)
        vval = tl.load(v + vo, mask=valid[:, None], other=0.0).to(tl.float32)
        k_sum += tl.sum(kval, axis=0)
        v_sum += tl.sum(vval, axis=0)
    k_mean = k_sum / count
    v_mean = v_sum / count

    # Same deterministic seed as rank1_block_moments: CFG batch 0, token 0.
    first_token = block * BLOCK
    first_offsets = (head * stride_kh + first_token * stride_kt
                     + dims * stride_kd)
    initial = tl.load(k + first_offsets).to(tl.float32) - k_mean
    initial /= tl.sqrt(tl.sum(initial * initial, axis=0) + 1.0e-12)

    power = tl.zeros((D,), tl.float32)
    for batch in tl.static_range(0, B):
        ko = (batch * stride_kb + head * stride_kh
              + token[:, None] * stride_kt + dims[None, :] * stride_kd)
        kval = tl.load(k + ko, mask=valid[:, None], other=0.0).to(tl.float32)
        dk = tl.where(valid[:, None], kval - k_mean[None, :], 0.0)
        projection = tl.sum(dk * initial[None, :], axis=1)
        power += tl.sum(dk * projection[:, None], axis=0)
    power /= count
    power /= tl.sqrt(tl.sum(power * power, axis=0) + 1.0e-12)

    eigenvalue = tl.zeros((), tl.float32)
    action = tl.zeros((D,), tl.float32)
    for batch in tl.static_range(0, B):
        ko = (batch * stride_kb + head * stride_kh
              + token[:, None] * stride_kt + dims[None, :] * stride_kd)
        vo = (batch * stride_vb + head * stride_vh
              + token[:, None] * stride_vt + dims[None, :] * stride_vd)
        kval = tl.load(k + ko, mask=valid[:, None], other=0.0).to(tl.float32)
        vval = tl.load(v + vo, mask=valid[:, None], other=0.0).to(tl.float32)
        dk = tl.where(valid[:, None], kval - k_mean[None, :], 0.0)
        dv = tl.where(valid[:, None], vval - v_mean[None, :], 0.0)
        projection = tl.sum(dk * power[None, :], axis=1)
        eigenvalue += tl.sum(projection * projection, axis=0)
        action += tl.sum(dv * projection[:, None], axis=0)
    eigenvalue /= count
    action /= count

    out = (head * NB + block) * D + dims
    # `_pool_source` historically performs the reduction in BF16 and casts the
    # stored summary to FP32 afterwards. Preserve that route-defining rounding
    # while retaining FP32 means internally for the moment calculation.
    tl.store(k_mean_out + out, k_mean.to(tl.bfloat16))
    tl.store(v_mean_out + out, v_mean.to(tl.bfloat16))
    tl.store(w_out + out, power)
    tl.store(u_out + out, action)
    tl.store(lam_out + head * NB + block, eigenvalue)


def fused_source_pool_rank1(k: torch.Tensor, v: torch.Tensor, block: int = 64):
    """Return K/V means, counts, and rank-1 moments for BHLD source tensors."""
    if k.shape != v.shape or k.ndim != 4:
        raise ValueError("k and v must have the same BHLD shape")
    B, H, L, D = k.shape
    if block != 64 or D != 128:
        raise ValueError("the fused source moment kernel requires block=64,D=128")
    NB = triton.cdiv(L, block)
    shape = (H, NB, D)
    km = torch.empty(shape, device=k.device, dtype=torch.float32)
    vm = torch.empty_like(km)
    w = torch.empty_like(km)
    u = torch.empty_like(km)
    lam = torch.empty((H, NB), device=k.device, dtype=torch.float32)
    _source_pool_rank1_kernel[(NB, H)](
        k, v, km, vm, w, u, lam, L,
        stride_kb=k.stride(0), stride_kh=k.stride(1),
        stride_kt=k.stride(2), stride_kd=k.stride(3),
        stride_vb=v.stride(0), stride_vh=v.stride(1),
        stride_vt=v.stride(2), stride_vd=v.stride(3),
        B=B, H=H, D=D, NB=NB, BLOCK=block,
        num_warps=8, num_stages=1,
    )
    counts = torch.full((NB,), block, device=k.device, dtype=torch.int64)
    counts[-1] = L - (NB - 1) * block
    return km, vm, counts, NB - (1 if L % block else 0), (w, u, lam)
