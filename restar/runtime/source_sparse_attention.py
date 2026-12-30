"""Execute exact context and OSR visual sources and merge using natural-log LSE.

Only full visual blocks can be sparse. Text and partial visual blocks remain
exact. Joint visual execution preserves per-source masks and grouped KV heads.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Optional

import torch

from restar.runtime.attention_execution_plan import ExecutionAction, SOURCE_CURRENT, SOURCE_HISTORY
from restar.runtime.csr_builder import (
    DEFAULT_BLOCK,
    GroupRoutes,
    concat_packed_group_routes,
    routes_from_packed_group_mask,
)
from restar.ops.split_kv_attention import (
    _dense_attention_with_lse,
    _merge_attention_states_in_place,
)

DEFAULT_HIST_QUERY_CHUNK = 8192
DEFAULT_QUERY_CHUNK = 0
DENSE_FOLD_MAX_TOKENS = 8192


_IDENTITY_EXACT_MAP_CACHE: dict[tuple, torch.Tensor] = {}


def _identity_exact_map(num_blocks: int, kv_heads: int, *, device) -> torch.Tensor:
    """Cached logical-to-physical identity map used to share one CuTe recipe."""
    key = (device.type, device.index, int(num_blocks), int(kv_heads))
    cached = _IDENTITY_EXACT_MAP_CACHE.get(key)
    if cached is None:
        cached = (
            torch.arange(num_blocks, device=device, dtype=torch.int32)[:, None]
            .expand(-1, kv_heads)
            .contiguous()
        )
        _IDENTITY_EXACT_MAP_CACHE[key] = cached
    return cached


def _dense_branch(q_blhd, k_blhd, v_blhd, scale, *, query_chunk=None):
    """Exact dense attention over one KV source with natural-log LSE."""
    if query_chunk is None or query_chunk <= 0 or q_blhd.shape[1] <= query_chunk:
        return _dense_attention_with_lse(q_blhd, k_blhd, v_blhd, scale)
    (outs, lses) = ([], [])
    for c0 in range(0, q_blhd.shape[1], query_chunk):
        (o, l) = _dense_attention_with_lse(q_blhd[:, c0 : c0 + query_chunk], k_blhd, v_blhd, scale)
        outs.append(o)
        lses.append(l)
    return (torch.cat(outs, dim=1), torch.cat(lses, dim=2))


def _expanded_osr_route(routes: GroupRoutes, batch: int) -> torch.Tensor:
    return routes.packed_exact.unsqueeze(0).expand(batch, -1, -1, -1).contiguous()


def _is_packed_riq(x) -> bool:
    return (
        x is not None
        and type(x).__name__ == "PackedSide"
        and (
            getattr(x, "quant_type", "")
            in ("riq-int2", "riq-mixed", "uniform-int2", "uniform-int4")
        )
    )


def _packed_codebook(k):
    """Load RIQ levels only when at least one Key bucket actually uses them."""
    needs_book = any((b["kind"].removesuffix("-centered") == "riq" for b in k.buckets.values()))
    if not needs_book:
        return None
    from restar.riq.packed import key_codebook

    return key_codebook(k.shape[1], k.device)


def _materialize_packed_source(k, v):
    """Decode packed history only when the execution plan keeps it dense."""
    if not _is_packed_riq(k):
        return (k, v)
    from restar.riq.fused_dequant import decode_pair

    book = _packed_codebook(k)
    return decode_pair(k, v, codebook=book, dtype=torch.bfloat16)


def run_osr_branch(q_blhd, k, v, routes: GroupRoutes, scale):
    """Apply exact blocks and pooled correction in a single online softmax."""
    from restar_kernels.attention import restar_attention

    N = routes.kv_len
    packed = _expanded_osr_route(routes, q_blhd.shape[0])
    exact_map = pooled_k = pooled_v = None
    if _is_packed_riq(k):
        if not _is_packed_riq(v) or k.route_meta is None:
            raise RuntimeError("packed ReSTAR OSR history is missing its K/V metadata")
        from restar.riq.fused_dequant import compact_route, decode_compact_pair

        (block_map, exact_map) = compact_route(routes, int(k.shape[1]))
        book = _packed_codebook(k)
        (kk, vv) = decode_compact_pair(k, v, block_map, codebook=book, dtype=torch.bfloat16)
        meta = k.route_meta
        pooled_k = meta["k_per_batch"].permute(0, 2, 1, 3).contiguous()
        pooled_v = (
            (meta["v_per_batch"] * float(meta["block"]))
            .permute(0, 2, 1, 3)
            .to(torch.bfloat16)
            .contiguous()
        )
        pooled_k = pooled_k.to(torch.bfloat16)
        qc = q_blhd.contiguous()
    else:
        kk = k[:, :, :N].permute(0, 2, 1, 3).contiguous()
        vv = v[:, :, :N].permute(0, 2, 1, 3).contiguous()
        qc = q_blhd.contiguous()
    (out, lse) = restar_attention(
        qc,
        kk,
        vv,
        scale=float(scale),
        route=packed,
        return_lse=True,
        pooled_k=pooled_k,
        pooled_v=pooled_v,
        exact_block_map=exact_map,
    )
    lse = lse.permute(0, 2, 1).contiguous()
    return (out, lse)


def _execute_fused_visual_sources(q, q_blhd, sources, history_route, current_route, scale):
    """Run history+current in one CuTe call, leaving only one context merge."""
    from restar_kernels.attention import restar_attention

    if _is_packed_riq(sources.k_visual):
        return _execute_fused_packed_visual_sources(
            q, q_blhd, sources, history_route, current_route, scale
        )
    B = q.shape[0]
    nh, nc = history_route.kv_len, current_route.kv_len
    text_tokens = 0 if sources.k_text is None else sources.k_text.shape[2]
    fuse_text = (
        sources.k_visual.shape[2] == nh
        and sources.k_current.shape[2] == nc
        and (0 < text_tokens <= history_route.block_size)
    )
    route = concat_packed_group_routes(history_route, current_route, source="visual")
    if fuse_text:
        text_packed = torch.ones(
            (route.num_q_blocks, route.n_groups, 1),
            device=route.packed_exact.device,
            dtype=torch.int32,
        )
        text_route = routes_from_packed_group_mask(
            text_packed, num_kv_blocks=1, block_size=route.block_size, source="text"
        )
        route = concat_packed_group_routes(route, text_route, source="visual+text")
    packed = _expanded_osr_route(route, B)
    k_parts = [
        sources.k_visual[:, :, :nh].permute(0, 2, 1, 3),
        sources.k_current[:, :, :nc].permute(0, 2, 1, 3),
    ]
    v_parts = [
        sources.v_visual[:, :, :nh].permute(0, 2, 1, 3),
        sources.v_current[:, :, :nc].permute(0, 2, 1, 3),
    ]
    if fuse_text:
        k_parts.append(sources.k_text.permute(0, 2, 1, 3))
        v_parts.append(sources.v_text.permute(0, 2, 1, 3))
    kk = torch.cat(k_parts, dim=1).contiguous()
    vv = torch.cat(v_parts, dim=1).contiguous()
    qc = q_blhd.contiguous()
    (acc, acc_lse) = restar_attention(qc, kk, vv, scale=float(scale), route=packed, return_lse=True)
    acc_lse = acc_lse.permute(0, 2, 1).contiguous()
    (dense_k, dense_v) = ([], [])
    if not fuse_text and sources.k_text is not None and sources.k_text.shape[2]:
        dense_k.append(sources.k_text)
        dense_v.append(sources.v_text)
    if sources.k_visual is not None and sources.k_visual.shape[2] > nh:
        dense_k.append(sources.k_visual[:, :, nh:])
        dense_v.append(sources.v_visual[:, :, nh:])
    if sources.k_current is not None and sources.k_current.shape[2] > nc:
        dense_k.append(sources.k_current[:, :, nc:])
        dense_v.append(sources.v_current[:, :, nc:])
    if dense_k:
        k_ctx = torch.cat(dense_k, dim=2).permute(0, 2, 1, 3)
        v_ctx = torch.cat(dense_v, dim=2).permute(0, 2, 1, 3)
        (o, lse) = _dense_branch(q_blhd, k_ctx, v_ctx, scale)
        _merge_attention_states_in_place(acc, acc_lse, o, lse)
    return acc


def _execute_fused_packed_visual_sources(q, q_blhd, sources, history_route, current_route, scale):
    """One OSR call over compact decoded history plus ordinary current KV."""
    from restar.riq.fused_dequant import _riq_staging_eligible

    if (
        q_blhd.is_cuda
        and torch.cuda.get_device_capability(q_blhd.device) == (9, 0)
        and (q_blhd.dtype == torch.bfloat16)
        and (q_blhd.shape[-1] == 128)
        and (sources.k_current.dtype == torch.bfloat16)
        and (sources.v_current.dtype == torch.bfloat16)
        and (sources.k_current.stride(-1) == sources.v_current.stride(-1) == 1)
        and (sources.k_current.shape == sources.v_current.shape)
        and (getattr(sources.k_visual, "n_vis", 0) > 0)
        and (sources.k_visual.n_vis % 64 == 0)
        and (current_route.kv_len > 0)
        and (current_route.kv_len % 64 == 0)
        and _riq_staging_eligible(sources.k_visual, sources.v_visual)
    ):
        from restar.riq.attention import execute

        return execute(q_blhd, sources, history_route, current_route, scale)
    from restar_kernels.attention import restar_attention
    from restar_kernels.attention.preprocess import _reduce_kv
    from restar.riq.fused_dequant import (
        compact_route,
        decode_compact_pair,
        decode_history_current_pair,
        decode_pair,
    )

    (kh, vh) = (sources.k_visual, sources.v_visual)
    (B, _, Hq, _) = q_blhd.shape
    Hkv = int(kh.shape[1])
    nc = current_route.kv_len
    route = concat_packed_group_routes(history_route, current_route, source="visual")
    packed = _expanded_osr_route(route, B)
    union_pressure = float(history_route.density) * int(history_route.num_q_blocks)
    compact_cutoff = float(os.environ.get("INFINITYSTAR_RIQ_COMPACT_UNION_PRESSURE", "4.0"))
    use_compact = union_pressure < compact_cutoff
    if use_compact:
        (block_map, hist_exact_map) = compact_route(history_route, Hkv)
    else:
        block_map = hist_exact_map = None
    book = _packed_codebook(kh)
    use_joint = not use_compact and os.environ.get("INFINITYSTAR_RIQ_JOINT_STAGE", "1") != "0"
    from restar.riq.fused_dequant import _riq_staging_eligible

    use_full_pooled = (
        use_joint
        and _riq_staging_eligible(kh, vh)
        and (os.environ.get("INFINITYSTAR_RIQ_FULL_POOLED", "0") == "1")
    )
    if use_compact:
        (hk, hv) = decode_compact_pair(kh, vh, block_map, codebook=book, dtype=torch.bfloat16)
        U = int(block_map.shape[1])
    elif use_joint:
        (kk, vv, ckc, cvc) = decode_history_current_pair(
            kh,
            vh,
            sources.k_current,
            sources.v_current,
            nc,
            codebook=book,
            dtype=torch.bfloat16,
            **{"full_pooled": True} if use_full_pooled else {},
        )
        U = history_route.num_kv_blocks
    else:
        (hk, hv) = decode_pair(kh, vh, codebook=book, dtype=torch.bfloat16, bthd=True)
        U = history_route.num_kv_blocks
    if not use_joint:
        ck = sources.k_current[:, :, :nc].permute(0, 2, 1, 3).contiguous()
        cv = sources.v_current[:, :, :nc].permute(0, 2, 1, 3).contiguous()
        kk = torch.cat((hk, ck), dim=1)
        vv = torch.cat((hv, cv), dim=1)
        (ckc, cvc) = _reduce_kv(ck, cv)
    qc = q_blhd.contiguous()
    meta = kh.route_meta
    if use_full_pooled:
        (pooled_k, pooled_v) = (ckc, cvc)
    else:
        hkc = meta["k_per_batch"].permute(0, 2, 1, 3).to(torch.bfloat16).contiguous()
        hvc = (
            (meta["v_per_batch"] * float(meta["block"]))
            .permute(0, 2, 1, 3)
            .to(torch.bfloat16)
            .contiguous()
        )
        pooled_k = torch.cat((hkc, ckc), dim=1)
        pooled_v = torch.cat((hvc, cvc), dim=1)
    if use_compact:
        curr_map = (
            torch.arange(current_route.num_kv_blocks, device=q.device, dtype=torch.int32) + U
        )[:, None].expand(-1, Hkv)
        exact_map = torch.cat((hist_exact_map, curr_map), dim=0).contiguous()
    else:
        exact_map = _identity_exact_map(route.num_kv_blocks, Hkv, device=q.device)
    (acc, acc_lse) = restar_attention(
        qc,
        kk,
        vv,
        scale=float(scale),
        route=packed,
        return_lse=True,
        pooled_k=pooled_k,
        pooled_v=pooled_v,
        exact_block_map=exact_map,
    )
    acc_lse = acc_lse.permute(0, 2, 1).contiguous()
    (dense_k, dense_v) = ([], [])
    if kh.text is not None and int(kh.text.shape[2]):
        dense_k.append(kh.text)
        dense_v.append(vh.text)
    if sources.k_text is not None and sources.k_text.shape[2]:
        dense_k.append(sources.k_text)
        dense_v.append(sources.v_text)
    if sources.k_current.shape[2] > nc:
        dense_k.append(sources.k_current[:, :, nc:])
        dense_v.append(sources.v_current[:, :, nc:])
    if dense_k:
        k_ctx = torch.cat(dense_k, dim=2).permute(0, 2, 1, 3)
        v_ctx = torch.cat(dense_v, dim=2).permute(0, 2, 1, 3)
        (o, lse) = _dense_branch(q_blhd, k_ctx, v_ctx, scale)
        _merge_attention_states_in_place(acc, acc_lse, o, lse)
    return acc


def _fully_dense(q_blhd, sources, scale, action):
    """One FlashAttention call over [visual | text | current], as the model would."""
    from restar.riq.dense import eligible, execute

    if _is_packed_riq(sources.k_visual) and eligible(sources):
        return execute(q_blhd, sources, scale, action)
    (kv, vv) = _materialize_packed_source(sources.k_visual, sources.v_visual)
    ks = [t for t in (kv, sources.k_text, sources.k_current) if t is not None and t.shape[2] > 0]
    vs = [t for t in (vv, sources.v_text, sources.v_current) if t is not None and t.shape[2] > 0]
    if not ks:
        raise RuntimeError("ReSTAR OSR execute() was given no KV source at all")
    k = ks[0] if len(ks) == 1 else torch.cat(ks, dim=2)
    v = vs[0] if len(vs) == 1 else torch.cat(vs, dim=2)
    (out, _) = _dense_branch(
        q_blhd, k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3), scale, query_chunk=action.query_chunk
    )
    return out


@dataclass
class SourceInputs:
    """The three KV sources, already split, GQA-native, [B, Hkv, L, D]."""

    k_text: Optional[torch.Tensor] = None
    v_text: Optional[torch.Tensor] = None
    k_visual: Optional[object] = None
    v_visual: Optional[object] = None
    k_current: Optional[torch.Tensor] = None
    v_current: Optional[torch.Tensor] = None

    def length(self, name: str) -> int:
        t = getattr(self, f"k_{name}")
        return 0 if t is None else int(t.shape[2])


def _plan_branches(action, routes, sources):
    """Split the sources into one dense-context list and the per-source branches.

    Everything here is layout bookkeeping on views; nothing is computed, so it is
    done once per call and reused by every query chunk.
    """
    dense_parts = []

    def add_dense(name, k, v):
        if k is not None and k.shape[2] > 0:
            dense_parts.append((name, k, v))

    add_dense("text", sources.k_text, sources.v_text)
    branches = []
    for name, k_src, v_src, act in (
        (SOURCE_HISTORY, sources.k_visual, sources.v_visual, action.history),
        (SOURCE_CURRENT, sources.k_current, sources.v_current, action.current),
    ):
        if k_src is None or k_src.shape[2] == 0:
            continue
        route = routes.get(name) if act.is_sparse else None
        if route is None:
            (k_src, v_src) = _materialize_packed_source(k_src, v_src)
            if k_src.shape[2] <= DENSE_FOLD_MAX_TOKENS:
                add_dense(name, k_src, v_src)
            else:
                branches.append((name, "dense", k_src, v_src, None))
            continue
        n = route.kv_len
        branches.append((name, "sparse", k_src, v_src, route))
        if n < k_src.shape[2]:
            if _is_packed_riq(k_src):
                k_tail = getattr(k_src, "text", None)
                v_tail = getattr(v_src, "text", None)
                expected = int(k_src.shape[2]) - int(n)
                if (
                    k_tail is None
                    or v_tail is None
                    or int(k_tail.shape[2]) != expected
                    or (int(v_tail.shape[2]) != expected)
                ):
                    raise RuntimeError(f"packed {name} tail mismatch: expected {expected} tokens")
                add_dense(f"{name}-tail", k_tail, v_tail)
            else:
                add_dense(f"{name}-tail", k_src[:, :, n:], v_src[:, :, n:])
    ctx = None
    if dense_parts:
        dense_k = [p[1] for p in dense_parts]
        dense_v = [p[2] for p in dense_parts]
        k_ctx = dense_k[0] if len(dense_k) == 1 else torch.cat(dense_k, dim=2)
        v_ctx = dense_v[0] if len(dense_v) == 1 else torch.cat(dense_v, dim=2)
        ctx = (k_ctx.permute(0, 2, 1, 3), v_ctx.permute(0, 2, 1, 3))
    return ctx, branches


def resolve_query_chunk(action, Lq: int, block: int, n_branches: int) -> Optional[int]:
    """Chunk size in query tokens, rounded to whole query blocks, or None.

    A chunk must be a multiple of the query block so a route can be sliced by
    row; the final chunk may be short. Chunking is pointless when there is only
    one branch (nothing to merge) or the sequence is already small.
    """
    if n_branches <= 1:
        return None
    chunk = action.query_chunk if action.query_chunk else DEFAULT_QUERY_CHUNK
    if chunk <= 0 or Lq <= chunk:
        return None
    return max(block, chunk // block * block)


def execute(
    action: ExecutionAction,
    routes: dict,
    q: torch.Tensor,
    sources: SourceInputs,
    *,
    scale: float,
    scale_ind: int = -1,
) -> torch.Tensor:
    """Return [batch, query tokens, heads, dim], chunking single-source calls if requested."""
    (B, Hq, Lq, D) = q.shape
    q_blhd = routes.get("_q_bthd")
    if q_blhd is None:
        q_blhd = q.permute(0, 2, 1, 3)
    history_route = routes.get(SOURCE_HISTORY)
    current_route = routes.get(SOURCE_CURRENT)
    if history_route is not None and _is_packed_riq(sources.k_visual):
        consumer_k = sources.k_visual.for_consumer(int(scale_ind))
        if consumer_k is not sources.k_visual:
            sources = replace(sources, k_visual=consumer_k)
    fuse_sources = (
        os.environ.get("INFINITYSTAR_OSR_FUSE_SOURCES", "1") == "1"
        and history_route is not None
        and current_route is not None
        and sources.k_visual is not None
        and sources.k_current is not None
    )
    if fuse_sources:
        return _execute_fused_visual_sources(
            q, q_blhd, sources, history_route, current_route, scale
        )
    if not any((routes.get(name) is not None for name in (SOURCE_HISTORY, SOURCE_CURRENT))):
        return _fully_dense(q_blhd, sources, scale, action)
    (ctx, branches) = _plan_branches(action, routes, sources)
    if not branches and ctx is None:
        raise RuntimeError("ReSTAR OSR execute() was given no KV source at all")
    n_parts = len(branches) + (1 if ctx is not None else 0)
    block = next(
        (r.block_size for (_, kind, _, _, r) in branches if kind == "sparse"), DEFAULT_BLOCK
    )
    chunk = resolve_query_chunk(action, Lq, block, n_parts)
    if chunk is None:
        return _execute_span(q_blhd, ctx, branches, scale, 0, Lq)
    out = torch.empty(B, Lq, Hq, D, dtype=q.dtype, device=q.device)
    for c0 in range(0, Lq, chunk):
        c1 = min(c0 + chunk, Lq)
        out[:, c0:c1].copy_(
            _execute_span(q_blhd[:, c0:c1], ctx, branches, scale, c0, c1, chunked=True)
        )
    return out


def _execute_span(q_blhd, ctx, branches, scale, c0, c1, *, chunked=False):
    acc = acc_lse = None
    if ctx is not None:
        acc, acc_lse = _dense_branch(q_blhd, *ctx, scale)
    for _, kind, k_src, v_src, route in branches:
        if kind == "dense":
            o, lse = _dense_branch(
                q_blhd,
                k_src.permute(0, 2, 1, 3),
                v_src.permute(0, 2, 1, 3),
                scale,
                query_chunk=None if chunked else DEFAULT_HIST_QUERY_CHUNK,
            )
        else:
            if chunked:
                size = route.block_size
                route = route.slice_queries(c0 // size, (c1 + size - 1) // size)
            o, lse = run_osr_branch(q_blhd, k_src, v_src, route, scale)
        if acc is None:
            acc, acc_lse = o, lse
        else:
            _merge_attention_states_in_place(acc, acc_lse, o, lse)
        del o, lse
    return acc
