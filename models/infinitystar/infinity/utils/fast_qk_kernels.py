"""Optional Triton kernels for QK RMSNorm and in-place RoPE.

These kernels target InfinityStar Qwen attention shapes:
  q/k norm input: [B, L, H, D] contiguous, normalize last dim
  RoPE input:     q/k [B, H, L, D] with arbitrary strides, interleaved pairs

All public helpers are conservative: they return False on unsupported inputs so
callers can fall back to the existing implementation.
"""

from __future__ import annotations

import os
from typing import Optional

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover
    triton = None
    tl = None


@triton.jit
def _rmsnorm_inplace_kernel(
    x_ptr,
    w_ptr,
    n_rows,
    D: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / D
    inv = tl.rsqrt(mean_sq + eps)
    y = x * inv * w
    tl.store(x_ptr + row * D + offs, y, mask=mask)


@triton.jit
def _rmsnorm_rows_inplace_kernel(
    x_ptr,
    w_ptr,
    n_rows,
    D: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """RMSNorm several independent rows per CTA.

    InfinityStar uses D=128 but produces millions of Q rows at the final video
    scales.  The legacy one-row CTA therefore spent disproportionate time on
    scheduling. A small 2-D tile amortizes that cost while retaining one fp32
    reduction per row and the exact same BF16 destination contract.
    """
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_D)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < D)
    offsets = rows[:, None] * D + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=cols < D, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=1) / D
    inv = tl.rsqrt(mean_sq + eps)
    y = x * inv[:, None] * w[None, :]
    tl.store(x_ptr + offsets, y, mask=mask)


@triton.jit
def _exact_hidden_rmsnorm_finish_kernel(
    work_ptr,
    inv_ptr,
    weight_ptr,
    out_ptr,
    n_elements,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Finish exact FP32 RMSNorm with one streaming pointwise pass."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    rows = offsets // D
    cols = offsets - rows * D
    work = tl.load(work_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    inv = tl.load(inv_ptr + rows, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offsets, work * inv * weight, mask=mask)


@triton.jit
def _rope_one_inplace_kernel(
    x_ptr,
    rope_ptr,
    total_rows,
    H,
    L,
    half_D: tl.constexpr,
    sxb,
    sxh,
    sxl,
    sxd,
    sr0,
    srl,
    srd,
    BLOCK_HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < half_D

    l = pid % L
    h = (pid // L) % H
    b = pid // (L * H)
    base = x_ptr + b * sxb + h * sxh + l * sxl

    real_ptr = base + (offs * 2) * sxd
    imag_ptr = base + (offs * 2 + 1) * sxd
    real = tl.load(real_ptr, mask=mask, other=0.0).to(tl.float32)
    imag = tl.load(imag_ptr, mask=mask, other=0.0).to(tl.float32)
    cos = tl.load(rope_ptr + 0 * sr0 + l * srl + offs * srd, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(rope_ptr + 1 * sr0 + l * srl + offs * srd, mask=mask, other=0.0).to(tl.float32)
    out_r = real * cos - imag * sin
    out_i = real * sin + imag * cos
    tl.store(real_ptr, out_r, mask=mask)
    tl.store(imag_ptr, out_i, mask=mask)


@triton.jit
def _rope_rows_inplace_kernel(
    x_ptr,
    rope_ptr,
    total_rows,
    H,
    L,
    half_D: tl.constexpr,
    sxb,
    sxh,
    sxl,
    sxd,
    sr0,
    srl,
    srd,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    """Apply independent RoPE rows in a 2-D CTA tile."""
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_HALF)
    mask = (rows[:, None] < total_rows) & (cols[None, :] < half_D)

    l = rows % L
    h = (rows // L) % H
    b = rows // (L * H)
    base = x_ptr + b[:, None] * sxb + h[:, None] * sxh + l[:, None] * sxl
    real_ptr = base + (cols[None, :] * 2) * sxd
    imag_ptr = base + (cols[None, :] * 2 + 1) * sxd
    real = tl.load(real_ptr, mask=mask, other=0.0).to(tl.float32)
    imag = tl.load(imag_ptr, mask=mask, other=0.0).to(tl.float32)
    rope_base = rope_ptr + l[:, None] * srl + cols[None, :] * srd
    cos = tl.load(rope_base + 0 * sr0, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(rope_base + 1 * sr0, mask=mask, other=0.0).to(tl.float32)
    out_r = real * cos - imag * sin
    out_i = real * sin + imag * cos
    tl.store(real_ptr, out_r, mask=mask)
    tl.store(imag_ptr, out_i, mask=mask)


@triton.jit
def _exact_norm_rope_rows_inplace_kernel(
    x_ptr,
    inv_ptr,
    w_ptr,
    rope_ptr,
    total_rows,
    H,
    chunk_len,
    rope_start,
    sxb,
    sxl,
    sxh,
    sxd,
    sib,
    sil,
    sih,
    sr0,
    srl,
    srd,
    BLOCK_ROWS: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Fuse exact RMSNorm's writeback with RoPE.

    ``inv_ptr`` is deliberately produced by the existing PyTorch fp32
    reduction.  The explicit BF16 cast below preserves the reference's
    normalization/rotation rounding boundary, while eliminating the fp32
    scale, weight, BF16 copy, and subsequent standalone RoPE memory passes.
    """
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    pair = tl.arange(0, HALF_D)
    row_mask = rows < total_rows
    mask = row_mask[:, None]

    h = rows % H
    local_l = (rows // H) % chunk_len
    b = rows // (H * chunk_len)
    base = (
        x_ptr + b[:, None] * sxb + local_l[:, None] * sxl
        + h[:, None] * sxh
    )
    even_ptr = base + (2 * pair[None, :]) * sxd
    odd_ptr = base + (2 * pair[None, :] + 1) * sxd
    even = tl.load(even_ptr, mask=mask, other=0.0).to(tl.float32)
    odd = tl.load(odd_ptr, mask=mask, other=0.0).to(tl.float32)
    inv = tl.load(
        inv_ptr + b * sib + local_l * sil + h * sih,
        mask=row_mask,
        other=0.0,
    ).to(tl.float32)
    w_even = tl.load(w_ptr + 2 * pair).to(tl.float32)
    w_odd = tl.load(w_ptr + 2 * pair + 1).to(tl.float32)

    # Two fp32 multiplies followed by the same BF16 materialization boundary
    # as FastRMSNorm.forward_inplace -> rope_inplace.
    even = (even * inv[:, None] * w_even[None, :]).to(
        tl.bfloat16
    ).to(tl.float32)
    odd = (odd * inv[:, None] * w_odd[None, :]).to(
        tl.bfloat16
    ).to(tl.float32)

    rope_l = rope_start + local_l
    rope_base = rope_ptr + rope_l[:, None] * srl + pair[None, :] * srd
    cos = tl.load(rope_base, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(rope_base + sr0, mask=mask, other=0.0).to(tl.float32)
    out_even = even * cos - odd * sin
    out_odd = even * sin + odd * cos
    tl.store(even_ptr, out_even, mask=mask)
    tl.store(odd_ptr, out_odd, mask=mask)


@triton.jit
def _fp32_mul_rn(value):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $1;", "=f,f", [value],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _fp32_add_rn(lhs, rhs):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=f,f,f", [lhs, rhs],
        dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _aten_exact_rms_inv_d128_kernel(
    x_ptr,
    inv_ptr,
    rows,
    eps: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    """Bit-exact reconstruction of ATen's contiguous D=128 mean reduction.

    PyTorch maps 16 independent rows to a 32x16 CUDA block.  Each lane reduces
    four values spaced by 32, then ``Reduce.cuh::block_x_reduce`` combines lanes
    with shuffle-down offsets 1,2,4,8,16.  Inline round-to-nearest PTX prevents
    LLVM contraction/reassociation from changing the FP32 reduction tree.
    """
    row = tl.program_id(0) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    lane = tl.arange(0, 32)
    valid = row[:, None] < rows
    base = row[:, None] * 128 + lane[None, :]

    v0 = tl.load(x_ptr + base, mask=valid, other=0.0).to(tl.float32)
    v1 = tl.load(x_ptr + base + 32, mask=valid, other=0.0).to(tl.float32)
    v2 = tl.load(x_ptr + base + 64, mask=valid, other=0.0).to(tl.float32)
    v3 = tl.load(x_ptr + base + 96, mask=valid, other=0.0).to(tl.float32)

    value = _fp32_add_rn(
        _fp32_add_rn(_fp32_mul_rn(v0), _fp32_mul_rn(v1)),
        _fp32_mul_rn(v2),
    )
    value = _fp32_add_rn(value, _fp32_mul_rn(v3))
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 1, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 2, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 4, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 8, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 16, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)

    mean = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, 0f3c000000;", "=f,f", [value],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    shifted = _fp32_add_rn(mean, tl.full(mean.shape, eps, tl.float32))
    inv = tl.inline_asm_elementwise(
        "rsqrt.approx.f32 $0, $1;", "=f,f", [shifted],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    tl.store(
        inv_ptr + row[:, None] + lane[None, :] * 0,
        inv,
        mask=(row[:, None] < rows) & (lane[None, :] == 0),
    )


@triton.jit
def _aten_exact_rmsnorm_rope_d128_inplace_kernel(
    x_ptr,
    w_ptr,
    rope_ptr,
    rows,
    H,
    L,
    eps: tl.constexpr,
    sr0,
    srl,
    srd,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    """One-kernel, bit-exact ATen RMS reduction plus Norm/RoPE.

    One warp owns one D=128 row and reproduces ATen's four-value lane
    accumulation and ascending shuffle tree.  After broadcasting lane zero's
    inverse RMS, each lane processes two adjacent RoPE pairs.  The second read
    of the BF16 row is intentional: it keeps the exact reduction layout while
    eliminating the inverse-RMS tensor, its HBM round trip, and one launch.
    """
    row = tl.program_id(0) * ROWS_PER_PROGRAM + tl.arange(0, ROWS_PER_PROGRAM)
    lane = tl.arange(0, 32)
    valid = row[:, None] < rows
    base = row[:, None] * 128 + lane[None, :]

    v0 = tl.load(x_ptr + base, mask=valid, other=0.0).to(tl.float32)
    v1 = tl.load(x_ptr + base + 32, mask=valid, other=0.0).to(tl.float32)
    v2 = tl.load(x_ptr + base + 64, mask=valid, other=0.0).to(tl.float32)
    v3 = tl.load(x_ptr + base + 96, mask=valid, other=0.0).to(tl.float32)
    value = _fp32_add_rn(
        _fp32_add_rn(_fp32_mul_rn(v0), _fp32_mul_rn(v1)),
        _fp32_mul_rn(v2),
    )
    value = _fp32_add_rn(value, _fp32_mul_rn(v3))
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 1, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 2, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 4, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 8, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)
    other = tl.inline_asm_elementwise(
        "shfl.sync.down.b32 $0, $1, 16, 0x1f, 0xffffffff;",
        "=f,f", [value], dtype=tl.float32, is_pure=True, pack=1,
    )
    value = _fp32_add_rn(value, other)
    mean = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, 0f3c000000;", "=f,f", [value],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    shifted = _fp32_add_rn(mean, tl.full(mean.shape, eps, tl.float32))
    inv = tl.inline_asm_elementwise(
        "rsqrt.approx.f32 $0, $1;", "=f,f", [shifted],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    inv = tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, 0, 0x1f, 0xffffffff;",
        "=f,f", [inv], dtype=tl.float32, is_pure=True, pack=1,
    )

    token = (row // H) % L
    for pair_group in tl.static_range(0, 2):
        pair = lane + pair_group * 32
        even_offset = row[:, None] * 128 + 2 * pair[None, :]
        odd_offset = even_offset + 1
        even = tl.load(x_ptr + even_offset, mask=valid, other=0.0).to(tl.float32)
        odd = tl.load(x_ptr + odd_offset, mask=valid, other=0.0).to(tl.float32)
        w_even = tl.load(w_ptr + 2 * pair).to(tl.float32)
        w_odd = tl.load(w_ptr + 2 * pair + 1).to(tl.float32)
        even = (even * inv * w_even[None, :]).to(tl.bfloat16).to(tl.float32)
        odd = (odd * inv * w_odd[None, :]).to(tl.bfloat16).to(tl.float32)
        rope_base = rope_ptr + token[:, None] * srl + pair[None, :] * srd
        cos = tl.load(rope_base, mask=valid, other=1.0).to(tl.float32)
        sin = tl.load(rope_base + sr0, mask=valid, other=0.0).to(tl.float32)
        tl.store(x_ptr + even_offset, even * cos - odd * sin, mask=valid)
        tl.store(x_ptr + odd_offset, even * sin + odd * cos, mask=valid)


@triton.jit
def _fused_rmsnorm_rope_rows_inplace_kernel(
    x_ptr,
    w_ptr,
    rope_ptr,
    total_rows,
    H,
    L,
    eps: tl.constexpr,
    sxb,
    sxl,
    sxh,
    sxd,
    sr0,
    srl,
    srd,
    BLOCK_ROWS: tl.constexpr,
    HALF_D: tl.constexpr,
    REDUCE_MODE: tl.constexpr,
):
    """Fuse the complete D=128 RMSNorm reduction and RoPE into one pass.

    The exact path above intentionally preserves PyTorch's reduction tree and
    only fuses its pointwise tail.  This opt-in kernel is the operator-ceiling
    candidate: every Q/K element is loaded once, reduced in fp32, normalized,
    rounded through BF16 at the same semantic boundary, rotated, and written
    once.  Keeping it behind an environment switch lets inference-level quality
    validation decide whether the different fp32 reduction tree is acceptable.
    """
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    pair = tl.arange(0, HALF_D)
    row_mask = rows < total_rows
    mask = row_mask[:, None]

    h = rows % H
    l = (rows // H) % L
    b = rows // (H * L)
    base = x_ptr + b[:, None] * sxb + l[:, None] * sxl + h[:, None] * sxh
    even_ptr = base + (2 * pair[None, :]) * sxd
    odd_ptr = base + (2 * pair[None, :] + 1) * sxd
    even = tl.load(even_ptr, mask=mask, other=0.0).to(tl.float32)
    odd = tl.load(odd_ptr, mask=mask, other=0.0).to(tl.float32)

    if REDUCE_MODE == 0:
        # Compact pair-wise tree used by the first operator-ceiling prototype.
        sum_sq = tl.sum(even * even + odd * odd, axis=1)
    elif ((REDUCE_MODE == 1 or REDUCE_MODE == 2)
          or (REDUCE_MODE == 8 or REDUCE_MODE == 9)):
        # PyTorch's CUDA row reduction vectorizes D=128 across one warp.  Keep
        # the candidate thread-local accumulation order explicit, then let the
        # length-32 tl.sum lower to a single warp shuffle reduction.  Modes 1
        # and 2 cover the strided and contiguous vector mappings used by ATen
        # reduction templates; tensor parity tests choose the exact mapping.
        lane = tl.arange(0, 32)
        if REDUCE_MODE == 1 or REDUCE_MODE == 8:
            i0, i1, i2, i3 = lane, lane + 32, lane + 64, lane + 96
        else:
            i0, i1, i2, i3 = 4 * lane, 4 * lane + 1, 4 * lane + 2, 4 * lane + 3
        v0 = tl.load(base + i0[None, :] * sxd, mask=row_mask[:, None], other=0.0).to(tl.float32)
        v1 = tl.load(base + i1[None, :] * sxd, mask=row_mask[:, None], other=0.0).to(tl.float32)
        v2 = tl.load(base + i2[None, :] * sxd, mask=row_mask[:, None], other=0.0).to(tl.float32)
        v3 = tl.load(base + i3[None, :] * sxd, mask=row_mask[:, None], other=0.0).to(tl.float32)
        if REDUCE_MODE == 8 or REDUCE_MODE == 9:
            # ATen's pow kernel materializes every square before reduce_kernel.
            # Explicit mul.rn instructions prevent LLVM from contracting a
            # square-plus-accumulate into FMA in this fused reconstruction.
            s0 = tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $1;", "=f,f", [v0],
                dtype=tl.float32, is_pure=True, pack=1,
            )
            s1 = tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $1;", "=f,f", [v1],
                dtype=tl.float32, is_pure=True, pack=1,
            )
            s2 = tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $1;", "=f,f", [v2],
                dtype=tl.float32, is_pure=True, pack=1,
            )
            s3 = tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $1;", "=f,f", [v3],
                dtype=tl.float32, is_pure=True, pack=1,
            )
            partial = ((s0 + s1) + s2) + s3
        else:
            partial = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3
        sum_sq = tl.sum(partial, axis=1)
    elif REDUCE_MODE == 3 or REDUCE_MODE == 4:
        lane = tl.arange(0, 16)
        partial = tl.zeros((BLOCK_ROWS, 16), tl.float32)
        for j in tl.static_range(0, 8):
            idx = lane + 16 * j if REDUCE_MODE == 3 else 8 * lane + j
            value = tl.load(
                base + idx[None, :] * sxd,
                mask=row_mask[:, None], other=0.0,
            ).to(tl.float32)
            partial += value * value
        sum_sq = tl.sum(partial, axis=1)
    elif REDUCE_MODE == 5 or REDUCE_MODE == 6:
        lane = tl.arange(0, 64)
        i0 = lane if REDUCE_MODE == 5 else 2 * lane
        i1 = lane + 64 if REDUCE_MODE == 5 else 2 * lane + 1
        v0 = tl.load(base + i0[None, :] * sxd, mask=row_mask[:, None], other=0.0).to(tl.float32)
        v1 = tl.load(base + i1[None, :] * sxd, mask=row_mask[:, None], other=0.0).to(tl.float32)
        sum_sq = tl.sum(v0 * v0 + v1 * v1, axis=1)
    else:
        # Direct 128-wide reduction over the original interleaved layout.
        col = tl.arange(0, 2 * HALF_D)
        value = tl.load(
            base + col[None, :] * sxd,
            mask=row_mask[:, None], other=0.0,
        ).to(tl.float32)
        sum_sq = tl.sum(value * value, axis=1)
    inv = tl.rsqrt(sum_sq / (2 * HALF_D) + eps)
    w_even = tl.load(w_ptr + 2 * pair).to(tl.float32)
    w_odd = tl.load(w_ptr + 2 * pair + 1).to(tl.float32)
    even = (even * inv[:, None] * w_even[None, :]).to(
        tl.bfloat16
    ).to(tl.float32)
    odd = (odd * inv[:, None] * w_odd[None, :]).to(
        tl.bfloat16
    ).to(tl.float32)

    rope_base = rope_ptr + l[:, None] * srl + pair[None, :] * srd
    cos = tl.load(rope_base, mask=mask, other=1.0).to(tl.float32)
    sin = tl.load(rope_base + sr0, mask=mask, other=0.0).to(tl.float32)
    tl.store(even_ptr, even * cos - odd * sin, mask=mask)
    tl.store(odd_ptr, even * sin + odd * cos, mask=mask)


def triton_available() -> bool:
    return triton is not None and tl is not None and torch.cuda.is_available()


def finish_exact_hidden_rmsnorm_bf16(
    work: torch.Tensor,
    inv_rms: torch.Tensor,
    weight: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Fuse two FP32 multiplies and the BF16 writeback after exact reduction.

    ``work`` is the original BF16 input promoted to FP32 and ``inv_rms`` is
    produced by the unchanged PyTorch FP32 reduction. Returning ``None`` keeps
    the caller's eager reference path available on unsupported runtimes.
    """
    if not triton_available():
        return None
    if not (
        work.is_cuda and inv_rms.is_cuda and weight.is_cuda
        and work.dtype == torch.float32
        and work.is_contiguous() and inv_rms.is_contiguous()
        and weight.is_contiguous() and weight.ndim == 1
    ):
        return None
    D = int(work.shape[-1])
    if D <= 0 or D != int(weight.numel()):
        return None
    rows = work.numel() // D
    if inv_rms.numel() != rows:
        return None
    out = torch.empty_like(work, dtype=torch.bfloat16)
    n_elements = int(work.numel())
    block = 256
    try:
        _exact_hidden_rmsnorm_finish_kernel[
            (triton.cdiv(n_elements, block),)
        ](
            work, inv_rms, weight, out, n_elements,
            D=D, BLOCK=block, num_warps=4,
        )
    except Exception:
        return None
    return out


def rmsnorm_inplace(x: torch.Tensor, weight: torch.Tensor, eps: float) -> bool:
    """Apply RMSNorm in-place to a contiguous [..., D] tensor."""
    if not triton_available():
        return False
    if not x.is_cuda or not weight.is_cuda or not x.is_contiguous() or weight.ndim != 1:
        return False
    if x.shape[-1] != weight.numel():
        return False
    D = int(x.shape[-1])
    if D <= 0 or D > 4096:
        return False
    n_rows = x.numel() // D
    if n_rows <= 0:
        return True
    block_d = triton.next_power_of_2(D)
    try:
        block_rows = int(os.environ.get("INFINITYSTAR_RMSNORM_BLOCK_ROWS", "8"))
        if block_rows not in (1, 2, 4, 8, 16):
            raise ValueError(
                "INFINITYSTAR_RMSNORM_BLOCK_ROWS must be one of 1,2,4,8,16"
            )
        if block_rows == 1:
            _rmsnorm_inplace_kernel[(n_rows,)](
                x,
                weight,
                n_rows,
                D,
                float(eps),
                BLOCK_D=block_d,
                num_warps=1 if block_d <= 64 else 4,
            )
        else:
            _rmsnorm_rows_inplace_kernel[(triton.cdiv(n_rows, block_rows),)](
                x,
                weight,
                n_rows,
                D,
                float(eps),
                BLOCK_ROWS=block_rows,
                BLOCK_D=block_d,
                num_warps=4 if block_rows <= 8 else 8,
            )
        return True
    except Exception:
        return False


def apply_qk_rmsnorm_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
) -> bool:
    """Normalize q and k in-place. Returns True only if both kernels ran."""
    ok_q = rmsnorm_inplace(q, q_weight, eps)
    if not ok_q:
        return False
    ok_k = rmsnorm_inplace(k, k_weight, eps)
    return bool(ok_k)


def exact_qk_rmsnorm_rope_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_eps: float,
    k_eps: float,
    rope_cache: torch.Tensor,
) -> bool:
    """Bit-exact fused reference RMSNorm writeback + in-place RoPE.

    Q/K remain in projection layout ``[B,L,H,D]``.  Reductions intentionally
    use the same chunked PyTorch fp32 expression as FastRMSNorm, so this is not
    the approximate all-Triton RMSNorm path.  Only the bandwidth-bound tail of
    normalization and the following RoPE kernel are fused.

    The helper validates the entire operation before mutating either tensor.
    Runtime kernel failures propagate: silently falling back after Q has been
    modified would corrupt inference.
    """
    if not triton_available():
        return False
    if not (
        q.is_cuda and k.is_cuda and rope_cache.is_cuda
        and q.is_contiguous() and k.is_contiguous()
        and q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16
        and q_weight.is_cuda and k_weight.is_cuda
    ):
        return False
    if q.ndim != 4 or k.ndim != 4:
        return False
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        return False
    if q.shape[-1] != q_weight.numel() or k.shape[-1] != k_weight.numel():
        return False
    B, L, _Hq, D = q.shape
    if B <= 0 or L <= 0 or D <= 0 or D % 2:
        return False
    half = D // 2
    # tl.arange requires a power-of-two compile-time range. InfinityStar uses
    # D=128; unsupported head sizes retain the reference two-kernel path.
    if half & (half - 1):
        return False
    rope = rope_cache[:, 0] if rope_cache.ndim == 6 else rope_cache
    if (
        rope.ndim != 5 or rope.shape[0] != 2
        or rope.shape[-2] < L or rope.shape[-1] < half
    ):
        return False

    chunk = int(os.environ.get("INFINITYSTAR_NORM_CHUNK_LEN", "16384"))
    if chunk <= 0:
        chunk = L
    block_rows = int(os.environ.get(
        "INFINITYSTAR_EXACT_QK_ROPE_BLOCK_ROWS", "4"
    ))
    if block_rows not in (1, 2, 4, 8, 16):
        raise ValueError(
            "INFINITYSTAR_EXACT_QK_ROPE_BLOCK_ROWS must be one of 1,2,4,8,16"
        )
    num_warps = int(os.environ.get(
        "INFINITYSTAR_EXACT_QK_ROPE_NUM_WARPS", "2"
    ))
    if num_warps not in (1, 2, 4, 8):
        raise ValueError(
            "INFINITYSTAR_EXACT_QK_ROPE_NUM_WARPS must be one of 1,2,4,8"
        )

    def launch_one(x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
        heads = int(x.shape[2])
        if os.environ.get("INFINITYSTAR_FUSED_QK_ROPE_FULL", "0") == "1":
            reduce_mode = int(os.environ.get(
                "INFINITYSTAR_FUSED_QK_ROPE_REDUCTION", "0"
            ))
            if reduce_mode not in range(10):
                raise ValueError(
                    "INFINITYSTAR_FUSED_QK_ROPE_REDUCTION must be in [0, 9]"
                )
            total_rows = B * L * heads
            _fused_rmsnorm_rope_rows_inplace_kernel[
                (triton.cdiv(total_rows, block_rows),)
            ](
                x,
                weight,
                rope,
                total_rows,
                heads,
                L,
                eps=float(eps),
                sxb=x.stride(0),
                sxl=x.stride(1),
                sxh=x.stride(2),
                sxd=x.stride(3),
                sr0=rope.stride(0),
                srl=rope.stride(-2),
                srd=rope.stride(-1),
                BLOCK_ROWS=block_rows,
                HALF_D=half,
                REDUCE_MODE=reduce_mode,
                num_warps=num_warps,
            )
            return
        if (
            D == 128
            and os.environ.get(
                "INFINITYSTAR_ATEN_EXACT_RMS_INV_FUSION", "0"
            ) == "1"
        ):
            total_rows = B * L * heads
            # Eight warps/rows per CTA gives the best measured occupancy on
            # H200 while preserving ATen's one-warp-per-row reduction tree.
            rows_per_program = 8
            inv = torch.empty(
                (B, L, heads, 1), device=x.device, dtype=torch.float32
            )
            _aten_exact_rms_inv_d128_kernel[
                (triton.cdiv(total_rows, rows_per_program),)
            ](
                x,
                inv,
                total_rows,
                eps=float(eps),
                ROWS_PER_PROGRAM=rows_per_program,
                num_warps=8,
            )
            _exact_norm_rope_rows_inplace_kernel[
                (triton.cdiv(total_rows, block_rows),)
            ](
                x,
                inv,
                weight,
                rope,
                total_rows,
                heads,
                L,
                0,
                x.stride(0),
                x.stride(1),
                x.stride(2),
                x.stride(3),
                inv.stride(0),
                inv.stride(1),
                inv.stride(2),
                rope.stride(0),
                rope.stride(-2),
                rope.stride(-1),
                BLOCK_ROWS=block_rows,
                HALF_D=half,
                num_warps=num_warps,
            )
            return
        for start in range(0, L, chunk):
            seg = x[:, start:start + chunk]
            # Do not replace this expression with the faster Triton reduction:
            # autoregressive sampling amplifies even tiny Q/K norm differences.
            work = seg.float()
            inv = torch.rsqrt(
                work.pow(2).mean(-1, keepdim=True).add_(float(eps))
            )
            total_rows = B * int(seg.shape[1]) * heads
            _exact_norm_rope_rows_inplace_kernel[
                (triton.cdiv(total_rows, block_rows),)
            ](
                seg,
                inv,
                weight,
                rope,
                total_rows,
                heads,
                int(seg.shape[1]),
                start,
                seg.stride(0),
                seg.stride(1),
                seg.stride(2),
                seg.stride(3),
                inv.stride(0),
                inv.stride(1),
                inv.stride(2),
                rope.stride(0),
                rope.stride(-2),
                rope.stride(-1),
                BLOCK_ROWS=block_rows,
                HALF_D=half,
                num_warps=num_warps,
            )

    launch_one(q, q_weight, q_eps)
    launch_one(k, k_weight, k_eps)
    return True


def rope_inplace(q: torch.Tensor, k: torch.Tensor, rope_cache: torch.Tensor) -> bool:
    """Apply interleaved RoPE to q/k in-place.

    q: [B, Hq, L, D], k: [B, Hk, L, D]
    rope_cache: original InfinityStar rope cache [2, 1, 1, 1, L, D/2]
                or squeezed [2, 1, 1, L, D/2].
    """
    if not triton_available():
        return False
    if not (q.is_cuda and k.is_cuda and rope_cache.is_cuda):
        return False
    if q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2] or q.shape[3] != k.shape[3]:
        return False
    B, Hq, L, D = q.shape
    Hk = int(k.shape[1])
    if D % 2 != 0 or L <= 0:
        return False
    half = D // 2
    # Match existing apply_rotary_emb: rope_cache[:, 0] -> [2, 1, 1, L, half]
    rope = rope_cache[:, 0] if rope_cache.ndim == 6 else rope_cache
    if rope.ndim != 5 or rope.shape[0] != 2 or rope.shape[-2] < L or rope.shape[-1] < half:
        return False
    block_half = triton.next_power_of_2(half)
    try:
        block_rows = int(os.environ.get("INFINITYSTAR_ROPE_BLOCK_ROWS", "4"))
        if block_rows not in (1, 2, 4, 8, 16):
            raise ValueError("INFINITYSTAR_ROPE_BLOCK_ROWS must be one of 1,2,4,8,16")
        kernel = (_rope_one_inplace_kernel if block_rows == 1
                  else _rope_rows_inplace_kernel)

        def launch(x, heads):
            total = B * heads * L
            grid = (total,) if block_rows == 1 else (triton.cdiv(total, block_rows),)
            kwargs = {"BLOCK_HALF": block_half,
                      "num_warps": 1 if block_rows == 1 else 4}
            if block_rows != 1:
                kwargs["BLOCK_ROWS"] = block_rows
            kernel[grid](
                x, rope, total, heads, L, half,
                x.stride(0), x.stride(1), x.stride(2), x.stride(3),
                rope.stride(0), rope.stride(-2), rope.stride(-1),
                **kwargs,
            )

        launch(q, Hq)
        launch(k, Hk)
        return True
    except Exception:
        return False
