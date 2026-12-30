"""Compute attention on separate KV sources and merge using log-sum-exp.

The FlashAttention implementation uses its low-level forward entry point
to obtain the log-sum-exp values without allocating an attention-sized
probability tensor.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Tuple

import torch


_LN2 = math.log(2.0)
_LOG2E = 1.0 / _LN2
_FLASHINFER_RAGGED_WRAPPERS = {}
_FLASHINFER_RAGGED_WORKSPACES = {}


def _flash_attention_with_lse(
    q: torch.Tensor,  # [B, Lq, Hq, D]
    k: torch.Tensor,  # [B, Lk, Hkv, D]
    v: torch.Tensor,  # [B, Lk, Hkv, D]
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return FlashAttention output and natural-log LSE without S_dmask.

    Output is [B, Lq, Hq, D] and LSE is fp32 [B, Hq, Lq].  This is an
    inference-only wrapper around an internal API tested with flash-attn
    2.7.4.post1.  Keeping ``return_softmax=False`` is essential: enabling it
    can create an attention-sized debug tensor.
    """
    if q.requires_grad or k.requires_grad or v.requires_grad:
        raise RuntimeError("Split-KV reference is inference-only; gradients are unsupported")
    try:
        from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "Split-KV requires flash-attn 2.7.4.post1's "
            "_wrapped_flash_attn_forward API"
        ) from exc

    try:
        out, lse, _s_dmask, _rng_state = _wrapped_flash_attn_forward(
            q,
            k,
            v,
            0.0,                         # dropout_p
            float(scale),
            causal=False,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )
    except TypeError as exc:
        raise RuntimeError(
            "Installed flash-attn has an incompatible internal forward API; "
            "ReSTAR was tested with flash-attn 2.7.4.post1"
        ) from exc
    return out, lse


def _flashinfer_attention_with_lse(
    q: torch.Tensor,  # [B, Lq, Hq, D]
    k: torch.Tensor,  # [B, Lk, Hkv, D]
    v: torch.Tensor,  # [B, Lk, Hkv, D]
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """FlashInfer prefill with GQA and natural-log LSE.

    The ragged wrapper consumes the flattened batch-major query. Convert
    its base-two LSE to the natural-log convention used by the merge.
    """
    try:
        import flashinfer
    except (ImportError, AttributeError) as exc:
        raise RuntimeError("FlashInfer dense attention backend is unavailable") from exc
    if q.requires_grad or k.requires_grad or v.requires_grad:
        raise RuntimeError("ReSTAR OSR dense attention is inference-only")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or k.shape != v.shape:
        raise ValueError("Dense attention expects Q/K/V in [B,L,H,D] layout")
    if q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Dense attention Q/K/V batch and head dimensions must match")
    if k.shape[2] == 0 or q.shape[2] % k.shape[2]:
        raise ValueError(
            f"GQA requires Hq divisible by Hkv, got {q.shape[2]} and {k.shape[2]}"
        )

    batch, query_len, query_heads, dim = q.shape
    kv_len, kv_heads = k.shape[1], k.shape[2]
    device_index = (
        q.device.index if q.device.index is not None else torch.cuda.current_device()
    )
    key = (
        device_index, batch, query_len, kv_len, query_heads, kv_heads, dim,
        q.dtype, k.dtype, float(scale),
    )
    cached = _FLASHINFER_RAGGED_WRAPPERS.get(key)
    if cached is None:
        workspace_mb = max(8, int(os.environ.get(
            "INFINITYSTAR_FLASHINFER_DENSE_WORKSPACE_MB", "16"
        )))
        workspace_key = (device_index, workspace_mb)
        workspace = _FLASHINFER_RAGGED_WORKSPACES.get(workspace_key)
        if workspace is None:
            # All dense branches execute serially. Sharing one scratch workspace
            # across their immutable shape plans avoids retaining 16 MB for
            # every late scale while preserving per-shape plan reuse.
            workspace = torch.empty(
                workspace_mb * 1024 * 1024, device=q.device, dtype=torch.uint8
            )
            _FLASHINFER_RAGGED_WORKSPACES[workspace_key] = workspace
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
            workspace, kv_layout="NHD", backend="auto"
        )
        qo_indptr = torch.arange(
            batch + 1, device=q.device, dtype=torch.int32
        ).mul_(query_len)
        kv_indptr = torch.arange(
            batch + 1, device=q.device, dtype=torch.int32
        ).mul_(kv_len)
        wrapper.plan(
            qo_indptr,
            kv_indptr,
            query_heads,
            kv_heads,
            dim,
            causal=False,
            pos_encoding_mode="NONE",
            sm_scale=float(scale),
            q_data_type=q.dtype,
            kv_data_type=k.dtype,
            o_data_type=q.dtype,
        )
        cached = (wrapper, qo_indptr, kv_indptr)
        _FLASHINFER_RAGGED_WRAPPERS[key] = cached
    wrapper = cached[0]
    q_flat = q.contiguous().view(batch * query_len, query_heads, dim)
    k_flat = k.contiguous().view(batch * kv_len, kv_heads, dim)
    v_flat = v.contiguous().view(batch * kv_len, kv_heads, dim)
    out, lse = wrapper.run(
        q_flat, k_flat, v_flat, return_lse=True
    )
    # Batch-ragged output is already batch-major, so both the BLHD result and
    # its large payload are zero-copy views. Only the small fp32 LSE is packed.
    out = out.view(batch, query_len, query_heads, dim)
    lse = lse.view(batch, query_len, query_heads).permute(
        0, 2, 1
    ).contiguous().mul_(_LN2)
    return out, lse


def _dense_attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch exact dense attention to the fastest shape-appropriate backend.

    ``auto`` keeps FlashAttention for normal/full attention and uses FlashInfer
    only for the long-query, short-context branch left beside sparse visual KV.
    """
    backend = os.environ.get(
        "INFINITYSTAR_DENSE_ATTENTION_BACKEND", "auto"
    ).strip().lower()
    if backend not in {"auto", "flashinfer", "flash_attn"}:
        raise ValueError(
            "INFINITYSTAR_DENSE_ATTENTION_BACKEND must be auto, flashinfer, "
            f"or flash_attn; got {backend!r}"
        )
    if backend == "auto":
        max_kv = int(os.environ.get(
            "INFINITYSTAR_DENSE_CONTEXT_MAX_TOKENS", "8192"
        ))
        min_query = int(os.environ.get(
            "INFINITYSTAR_DENSE_CONTEXT_MIN_QUERIES", "16384"
        ))
        backend = (
            "flashinfer"
            if q.shape[1] >= min_query and k.shape[1] <= max_kv
            else "flash_attn"
        )
    if backend == "flashinfer":
        return _flashinfer_attention_with_lse(q, k, v, scale)
    return _flash_attention_with_lse(q, k, v, scale)


def _merge_attention_states_torch_in_place(
    out_cur: torch.Tensor,  # [B, C, H, D]
    lse_cur: torch.Tensor,  # [B, H, C]
    out_hist: torch.Tensor,
    lse_hist: torch.Tensor,
) -> None:
    """Exact, stable merge into ``out_cur`` and ``lse_cur``.

    Only fp32 tensors of shape [B,H,C] are transient.  ``out_hist`` is released
    after every query chunk, keeping extra reserved memory bounded at long
    sequence lengths.
    """
    max_lse = torch.maximum(lse_cur, lse_hist)
    cur_weight = torch.exp(lse_cur - max_lse)
    hist_weight = torch.exp(lse_hist - max_lse)
    denominator = cur_weight + hist_weight
    merged_lse = max_lse + torch.log(denominator)
    cur_weight = cur_weight.permute(0, 2, 1).unsqueeze(-1)
    hist_weight = hist_weight.permute(0, 2, 1).unsqueeze(-1)
    denominator = denominator.permute(0, 2, 1).unsqueeze(-1)
    out_cur.mul_(cur_weight).add_(out_hist.mul_(hist_weight)).div_(denominator)
    lse_cur.copy_(merged_lse)


@lru_cache(maxsize=1)
def _flashinfer_merge_state_in_place():
    """Resolve FlashInfer lazily so dense-only users do not inherit a dependency."""
    try:
        from flashinfer import merge_state_in_place
    except (ImportError, AttributeError):
        return None
    return merge_state_in_place


def _can_use_flashinfer_merge(
    out_cur: torch.Tensor,
    lse_cur: torch.Tensor,
    out_hist: torch.Tensor,
    lse_hist: torch.Tensor,
) -> bool:
    """Whether the two states satisfy FlashInfer's fused-merge contract."""
    return (
        out_cur.is_cuda
        and out_cur.dtype in (torch.float16, torch.bfloat16)
        and out_cur.shape == out_hist.shape
        and lse_cur.shape == lse_hist.shape
        and out_cur.ndim == 4
        and lse_cur.ndim == 3
        and out_cur.shape[0] == lse_cur.shape[0]
        and out_cur.shape[1] == lse_cur.shape[2]
        and out_cur.shape[2] == lse_cur.shape[1]
        and out_cur.is_contiguous()
        and out_hist.is_contiguous()
        and lse_cur.dtype == torch.float32
        and lse_hist.dtype == torch.float32
    )


def _merge_attention_states_flashinfer_in_place(
    out_cur: torch.Tensor,
    lse_cur: torch.Tensor,
    out_hist: torch.Tensor,
    lse_hist: torch.Tensor,
) -> bool:
    """Fused state merge, including FlashInfer's undocumented log2 convention.

    FlashAttention and OSR attention return natural-log LSE, while FlashInfer's
    cascade merge kernels consume and return log2 LSE.  Feeding the natural LSE
    directly is numerically wrong (and can remain visually plausible), so both
    inputs are converted to log2 and the merged state is converted back.

    Returns ``False`` only when FlashInfer is unavailable or the tensors do not
    meet its zero-copy layout contract.  Kernel execution errors deliberately
    propagate: falling back after a possibly partial in-place update would hide
    corruption.
    """
    merge_state = _flashinfer_merge_state_in_place()
    if merge_state is None or not _can_use_flashinfer_merge(
        out_cur, lse_cur, out_hist, lse_hist
    ):
        return False

    bsz, query_len, heads, dim = out_cur.shape
    # Outputs are already BLHD-contiguous. LSE is BHL, so the only transient
    # state is two small fp32 BLH buffers; no output-sized arithmetic tensors are
    # materialized as in the eager merge.
    state_cur = lse_cur.permute(0, 2, 1).contiguous().reshape(
        bsz * query_len, heads
    )
    state_hist = lse_hist.permute(0, 2, 1).contiguous().reshape(
        bsz * query_len, heads
    )
    state_cur.mul_(_LOG2E)
    state_hist.mul_(_LOG2E)
    merge_state(
        out_cur.view(bsz * query_len, heads, dim),
        state_cur,
        out_hist.view(bsz * query_len, heads, dim),
        state_hist,
    )
    state_cur.mul_(_LN2)
    lse_cur.copy_(
        state_cur.view(bsz, query_len, heads).permute(0, 2, 1)
    )
    return True


def _merge_attention_states_in_place(
    out_cur: torch.Tensor,  # [B, C, H, D]
    lse_cur: torch.Tensor,  # [B, H, C]
    out_hist: torch.Tensor,
    lse_hist: torch.Tensor,
) -> None:
    """Merge two exact attention states using the selected backend.

    ``INFINITYSTAR_ATTENTION_MERGE_BACKEND`` accepts ``auto`` (default),
    ``flashinfer`` or ``torch``.  Auto uses the fused kernel only for a zero-copy
    compatible full state and retains the eager reference for strided query
    chunks and installations without FlashInfer.
    """
    backend = os.environ.get(
        "INFINITYSTAR_ATTENTION_MERGE_BACKEND", "auto"
    ).strip().lower()
    if backend not in {"auto", "flashinfer", "torch"}:
        raise ValueError(
            "INFINITYSTAR_ATTENTION_MERGE_BACKEND must be auto, flashinfer, "
            f"or torch; got {backend!r}"
        )
    if backend != "torch":
        used = _merge_attention_states_flashinfer_in_place(
            out_cur, lse_cur, out_hist, lse_hist
        )
        if used:
            return
        if backend == "flashinfer":
            raise RuntimeError(
                "FlashInfer fused merge was requested but is unavailable or "
                "the attention states do not satisfy its contiguous CUDA layout"
            )
    _merge_attention_states_torch_in_place(
        out_cur, lse_cur, out_hist, lse_hist
    )
