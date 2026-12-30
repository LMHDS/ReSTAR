# ReSTAR contributors modified this Sol-Attention file to build kernels for dynamic shapes and OSR execution.
"""Frozen Hopper kernel recipe with correction-mode specialization."""


import cutlass

from .fwd import OSRAttentionSplitForwardSm90
from .mainloop import OSRAttentionMainloopSm90


_SUPPORTED_CORRECTIONS = {"zeroth", "zeroth_stage2"}


def _make_kernel(
    *,
    kv_splits: int,
    correction: str,
    qhead_per_kvhead: int,
    assume_full_k_exact_blocks: bool,
    assume_full_route_groups: bool,
    static_num_full_route_groups: int,
    static_tail_valid_count: int,
    tail_exact_words1: bool,
    tail_physical_tile16: bool,
    tail16_lane_group_route_reduce: bool,
):
    if correction not in _SUPPORTED_CORRECTIONS:
        raise ValueError(f"unsupported correction mode: {correction}")
    kernel = OSRAttentionMainloopSm90 if kv_splits == 1 else OSRAttentionSplitForwardSm90

    return kernel(
        cutlass.BFloat16,
        head_dim=128,
        head_dim_v=128,
        qhead_per_kvhead=qhead_per_kvhead,
        is_causal=False,
        is_local=False,
        pack_gqa=False,
        tile_m=64,
        tile_n=64,
        num_stages=2 if correction == "zeroth_stage2" else 1,
        num_threads=128,
        osr_attention_assume_lane_group_route_reduce=(
            assume_full_k_exact_blocks and assume_full_route_groups
        ),
        osr_attention_assume_full_k_exact_blocks=assume_full_k_exact_blocks,
        osr_attention_tail_exact_words1=tail_exact_words1,
        osr_attention_assume_full_route_groups=assume_full_route_groups,
        osr_attention_static_num_full_route_groups=static_num_full_route_groups,
        osr_attention_static_tail_valid_count=static_tail_valid_count,
        osr_attention_tail_physical_tile16=tail_physical_tile16,
        # With dynamic sequence lengths the last KV block is the only block
        # that can be partial.  The mainloop computes its runtime extent.
        osr_attention_exact_mask_seqlen_last_only=not assume_full_k_exact_blocks,
        osr_attention_tail16_lane_group_route_reduce=(
            tail16_lane_group_route_reduce
        ),
        osr_attention_num_splits=kv_splits,
    )


def make_kernel(
    tokens: int,
    kv_splits: int,
    correction: str = "zeroth",
    *,
    qhead_per_kvhead: int = 1,
    physical_k_tokens: int | None = None,
):
    blocks = (tokens + 63) // 64
    full_groups, tail = divmod(blocks, 64)
    has_full_groups = tail == 0
    # With compact RIQ, `tokens` is the logical route length while K/V hold
    # only exact blocks.  Their physical tail determines whether exact TMA
    # loads need masking; route-group specialization still uses `tokens`.
    physical_k_tokens = tokens if physical_k_tokens is None else physical_k_tokens
    has_full_blocks = physical_k_tokens % 64 == 0
    return _make_kernel(
        kv_splits=kv_splits,
        correction=correction,
        qhead_per_kvhead=qhead_per_kvhead,
        assume_full_k_exact_blocks=has_full_blocks,
        assume_full_route_groups=has_full_groups,
        static_num_full_route_groups=(-1 if has_full_groups else full_groups),
        static_tail_valid_count=(-1 if has_full_groups else tail),
        tail_exact_words1=0 < tail <= 8,
        tail_physical_tile16=0 < tail <= 16,
        tail16_lane_group_route_reduce=tail == 16,
    )


def make_dynamic_kernel(
    kv_splits: int,
    correction: str = "zeroth",
    *,
    qhead_per_kvhead: int = 1,
    assume_full_k_exact_blocks: bool = False,
    assume_full_route_groups: bool = False,
):
    """Build one Hopper executable reusable across runtime B/Lq/Lkv extents.

    The generic mainloop already derives the route-group count and the final
    partial block from CuTe tensor shapes.  This recipe deliberately disables
    token-count constants so InfinityStar's scales share a compiled operator.
    """

    return _make_kernel(
        kv_splits=kv_splits,
        correction=correction,
        qhead_per_kvhead=qhead_per_kvhead,
        assume_full_k_exact_blocks=assume_full_k_exact_blocks,
        assume_full_route_groups=assume_full_route_groups,
        static_num_full_route_groups=-1,
        static_tail_valid_count=-1,
        tail_exact_words1=False,
        tail_physical_tile16=False,
        tail16_lane_group_route_reduce=False,
        # Unused outside persistent OSR.  Keep a legal positive extent in the
        # shared-storage type without scaling it to a particular sequence.
    )


__all__ = ["make_dynamic_kernel", "make_kernel"]
