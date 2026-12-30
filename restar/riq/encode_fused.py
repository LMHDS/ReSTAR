"""Fused RIQ Key encoder for the frozen 4-level codebook.

Each program owns a few independent 64-token/channel rows.  Assignment,
least-squares affine refinement, fp16 round-trip and final assignment stay in
registers, replacing the per-head sequence of PyTorch reductions and pointwise
kernels used by the reference encoder.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=[5, 6, 7, 8, 9, 10, 11, 12])
def _encode_kernel(
    X, C, Codes, Z, Scale,
    S, NH, NROWS, NG,
    X_SB, X_SH, X_SS, X_SD,
    ROWS_PER_PROGRAM: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    ITERS: tl.constexpr,
):
    rr = tl.program_id(0) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    cc = tl.arange(0, GROUP)
    valid_row = rr < NH * NROWS
    h = rr // NROWS
    inner = rr - h * NROWS
    b = inner // (NG * D)
    rem = inner - b * NG * D
    group = rem // D
    d = rem - group * D
    token = tl.minimum(group[:, None] * GROUP + cc[None, :], S - 1)
    xoff = (b[:, None] * X_SB + h[:, None] * X_SH
            + token * X_SS + d[:, None] * X_SD)
    x = tl.load(X + xoff, mask=valid_row[:, None], other=0.0).to(tl.float32)

    c0 = tl.load(C + h * 4 + 0, mask=valid_row, other=0.0).to(tl.float32)
    c1 = tl.load(C + h * 4 + 1, mask=valid_row, other=0.0).to(tl.float32)
    c2 = tl.load(C + h * 4 + 2, mask=valid_row, other=0.0).to(tl.float32)
    c3 = tl.load(C + h * 4 + 3, mask=valid_row, other=0.0).to(tl.float32)

    z = tl.min(x, axis=1)[:, None]
    scale = tl.maximum(tl.max(x, axis=1)[:, None] - z, 1.0e-8)
    mx = tl.sum(x, axis=1)[:, None] / GROUP

    for _ in range(ITERS):
        norm = (x - z) / scale
        best = tl.abs(norm - c0[:, None])
        code = tl.zeros((ROWS_PER_PROGRAM, GROUP), dtype=tl.int32)
        dist = tl.abs(norm - c1[:, None])
        take = dist < best
        code = tl.where(take, 1, code)
        best = tl.where(take, dist, best)
        dist = tl.abs(norm - c2[:, None])
        take = dist < best
        code = tl.where(take, 2, code)
        best = tl.where(take, dist, best)
        dist = tl.abs(norm - c3[:, None])
        take = dist < best
        code = tl.where(take, 3, code)
        cval = tl.where(code == 0, c0[:, None],
                        tl.where(code == 1, c1[:, None],
                                 tl.where(code == 2, c2[:, None], c3[:, None])))
        mc = tl.sum(cval, axis=1)[:, None] / GROUP
        cov = tl.sum(x * cval, axis=1)[:, None] / GROUP - mx * mc
        var = tl.sum(cval * cval, axis=1)[:, None] / GROUP - mc * mc
        snew = cov / tl.maximum(var, 1.0e-8)
        ok = (var > 1.0e-8) & (tl.abs(snew) > 1.0e-8)
        z = tl.where(ok, mx - snew * mc, z)
        scale = tl.where(ok, snew, scale)

    # The reference rounds affine parameters before its final assignment.
    z = z.to(tl.float16).to(tl.float32)
    scale = tl.maximum(scale.to(tl.float16).to(tl.float32), 2.0 ** -24)
    norm = (x - z) / scale
    best = tl.abs(norm - c0[:, None])
    code = tl.zeros((ROWS_PER_PROGRAM, GROUP), dtype=tl.int32)
    dist = tl.abs(norm - c1[:, None])
    take = dist < best
    code = tl.where(take, 1, code)
    best = tl.where(take, dist, best)
    dist = tl.abs(norm - c2[:, None])
    take = dist < best
    code = tl.where(take, 2, code)
    best = tl.where(take, dist, best)
    dist = tl.abs(norm - c3[:, None])
    take = dist < best
    code = tl.where(take, 3, code)

    tl.store(Codes + rr[:, None] * GROUP + cc[None, :], code.to(tl.uint8),
             mask=valid_row[:, None])
    tl.store(Z + rr[:, None], z.to(tl.float16), mask=valid_row[:, None])
    tl.store(Scale + rr[:, None], scale.to(tl.float16),
             mask=valid_row[:, None])


@torch.no_grad()
def riq_encode_fused(x: torch.Tensor, codebook: torch.Tensor, group: int = 64,
                      iters: int = 3):
    """Return the same logical tensors as ``riq_packed._riq_encode``.

    The production specialization is deliberately narrow: BF16/FP16 input,
    fp16 affine, D=128 and group=64.  Callers retain the reference fallback for
    every other shape or dtype.
    """
    if x.ndim != 4 or x.shape[-1] != 128 or group != 64:
        raise ValueError("fused RIQ encode requires [B,H,S,128], group=64")
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("fused RIQ encode requires CUDA BF16/FP16 input")
    if not 1 <= int(iters) <= 4:
        raise ValueError("fused RIQ encode supports 1..4 refinement rounds")
    B, H, S, D = map(int, x.shape)
    sp = ((S + group - 1) // group) * group
    nrows = B * (sp // group) * D
    codes = torch.empty((H, nrows, group), device=x.device, dtype=torch.uint8)
    z = torch.empty((H, nrows, 1), device=x.device, dtype=torch.float16)
    scale = torch.empty_like(z)
    cb = codebook.to(device=x.device, dtype=torch.float32).contiguous()
    if tuple(cb.shape) != (H, 4):
        raise ValueError(f"codebook must be [{H},4], got {tuple(cb.shape)}")
    rows_per_program = 4
    grid = (triton.cdiv(H * nrows, rows_per_program),)
    _encode_kernel[grid](
        x, cb, codes, z, scale,
        S, H, nrows, sp // group,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        ROWS_PER_PROGRAM=rows_per_program, GROUP=group, D=D, ITERS=int(iters),
        num_warps=4, num_stages=1,
    )
    return codes, z, scale, sp


__all__ = ["riq_encode_fused"]
