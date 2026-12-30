"""Select visual history and current blocks under a shared output-risk budget.

History, text and current tokens contribute to the pooled softmax and anchor.
The selector builds per-head masks and splits them into source-local routes.
Text and partial blocks always stay dense. Their true occupancy contributes
to the pooled probabilities, but they consume no deletion budget.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Optional

import torch

from restar.ops.osr_fused_cost import fused_source_pool_rank1
from restar.runtime.csr_builder import (
    routes_from_packed_group_mask,
    slice_packed_group_columns,
)


_SELECTOR_LAYOUT_CACHE = OrderedDict()
_SELECTOR_LAYOUT_CACHE_MAX = 64


def _cached_selector_layout(parts, device):
    """Reuse shape-only route metadata across layers and refinements."""
    key = (
        device.type,
        device.index,
        tuple(
            (p["name"], int(p["off"]), int(p["nb"]), int(p["n_full"]), bool(p["eligible"]))
            for p in parts
        ),
    )
    cached = _SELECTOR_LAYOUT_CACHE.get(key)
    if cached is not None:
        _SELECTOR_LAYOUT_CACHE.move_to_end(key)
        return cached
    total_blocks = sum(int(p["nb"]) for p in parts)
    candidate = torch.zeros(total_blocks, dtype=torch.bool, device=device)
    block_channel = torch.zeros(total_blocks, dtype=torch.int32, device=device)
    channel = 1
    for part in parts:
        start = int(part["off"])
        if part["eligible"] and part["n_full"] > 0:
            candidate[start : start + int(part["n_full"])] = True
            block_channel[start : start + int(part["n_full"])] = channel
            channel += 1
    result = (candidate, ~candidate, block_channel)
    _SELECTOR_LAYOUT_CACHE[key] = result
    while len(_SELECTOR_LAYOUT_CACHE) > _SELECTOR_LAYOUT_CACHE_MAX:
        _SELECTOR_LAYOUT_CACHE.popitem(last=False)
    return result


def _dispersion_packed_route(
    q,
    k_mean,
    v_mean,
    valid_count,
    moments,
    forced_exact,
    *,
    scale,
    tau_q,
    gamma,
    group_ranges,
    candidate_mask,
    block_channel_input,
    q_bthd_input=None,
):
    """Compute one residual-risk route per query head, shared across CFG."""
    from restar_kernels.attention.output_risk_dispersion import (
        dispersion_residual_factorized_cost,
        query_mean_variance,
        query_mean_variance_cfg_bthd,
        query_mean_variance_cfg_transpose,
    )

    B, Hq, _, _ = q.shape
    reuse_bthd = (
        q_bthd_input is not None
        and B == 2
        and q_bthd_input.is_contiguous()
        and tuple(q_bthd_input.shape) == (B, q.shape[2], Hq, q.shape[3])
    )
    fused_cfg_stats = (
        B == 2
        and q.is_contiguous()
        and os.environ.get("INFINITYSTAR_OSR_FUSED_CFG_QUERY_STATS", "1").strip() not in ("", "0")
    )
    if reuse_bthd:
        q_bthd = q_bthd_input
        q_mean, q_var = query_mean_variance_cfg_bthd(q_bthd)
    elif fused_cfg_stats:
        q_bthd, q_mean, q_var = query_mean_variance_cfg_transpose(q)
    else:
        q_bthd = q.permute(0, 2, 1, 3).contiguous()
        q_mean_b, q_var_b, _ = query_mean_variance(q_bthd)
        q_mean = q_mean_b.mean(0, keepdim=True)
        q_var = (q_var_b + (q_mean_b - q_mean).square()).mean(0, keepdim=True)

    # Keep the native KV head axis. The admission kernel maps query heads to
    # their KV heads without replicating block summaries across the GQA group.
    w, u_norm, lam = moments
    packed = dispersion_residual_factorized_cost(
        q_mean,
        q_var,
        k_mean.to(torch.bfloat16).unsqueeze(0),
        v_mean.float().unsqueeze(0),
        w.to(torch.bfloat16).unsqueeze(0),
        u_norm.float().unsqueeze(0),
        lam.float().unsqueeze(0),
        valid_count.float().clamp_min(1.0).log(),
        block_channel_input,
        channel_ranges=group_ranges,
        scale=(q.shape[-1] ** -0.5) if scale is None else float(scale),
        tau=float(tau_q),
        kappa_logit=float(os.environ.get("INFINITYSTAR_OSR_DISPERSION_KAPPA_LOGIT", "0.5")),
        mass_guard_gamma=float(gamma),
    )
    candidate = candidate_mask
    NB = forced_exact.numel()
    words = (NB + 31) // 32
    first_candidate = candidate & (candidate.cumsum(0) == 1)
    hard_exact = forced_exact | first_candidate
    padded = torch.nn.functional.pad(hard_exact, (0, words * 32 - NB))
    bit = torch.arange(32, device=q.device, dtype=torch.int64)
    force_words = (padded.reshape(words, 32).to(torch.int64) << bit).sum(-1).to(torch.int32)
    # q_bthd is also the exact contiguous layout consumed by the SM120
    # attention kernel.  Return it instead of discarding it and transposing the
    # same query tensor again in the executor.
    return packed | force_words.reshape(1, 1, 1, words), q_bthd


def build_osr_routes(
    *,
    q,
    k_visual,
    v_visual,
    k_text,
    v_text,
    k_current,
    v_current,
    block: int,
    tau_q: float,
    hist_eligible: bool,
    curr_eligible: bool,
    q_bthd_input=None,
    scale: Optional[float] = None,
    gamma: float = 0.3,
):
    """Build fresh exact-block masks for the eligible visual sources."""
    if block != 64:
        raise ValueError("OSR uses 64-token blocks")
    parts, off = [], 0
    for name, kk, vv, elig in (
        ("history", k_visual, v_visual, hist_eligible),
        ("text", k_text, v_text, False),
        ("current", k_current, v_current, curr_eligible),
    ):
        if kk is None or kk.shape[2] == 0:
            continue
        packed_meta = getattr(kk, "route_meta", None)
        if packed_meta is not None:
            if int(packed_meta["block"]) != int(block):
                raise ValueError(
                    f"packed history metadata uses block={packed_meta['block']}, "
                    f"selector requested block={block}"
                )
            kb = packed_meta.get("k_mean")
            vb = packed_meta.get("v_mean")
            if kb is None or vb is None:
                # Compact persistent metadata keeps only the per-CFG summaries
                # consumed by zeroth correction. Their mean is the exact shared
                # selector statistic that the legacy cache stored separately.
                kb = packed_meta["k_per_batch"].mean(0)
                vb = packed_meta["v_per_batch"].mean(0)
            cn = packed_meta["valid_count"]
            n_full = int(packed_meta["n_full"])
            fused_mom = packed_meta.get("mom")
        else:
            kb, vb, cn, n_full, fused_mom = fused_source_pool_rank1(kk, vv, block)
        if fused_mom is None:
            raise RuntimeError("OSR requires rank-one moments for each source")
        parts.append(
            dict(
                name=name,
                k=kb,
                v=vb,
                cnt=cn,
                off=off,
                nb=kb.shape[1],
                n_full=n_full,
                eligible=elig,
                mom=fused_mom,
                mom_u_is_norm=bool(
                    packed_meta is not None and packed_meta.get("mom_u_is_norm", False)
                ),
            )
        )
        off += kb.shape[1]

    ranges = [
        (p["off"], p["off"] + p["n_full"]) for p in parts if p["eligible"] and p["n_full"] > 0
    ]
    if not ranges:
        return {}
    cand, forced, owners = _cached_selector_layout(parts, q.device)
    k_all = torch.cat([p["k"] for p in parts], 1)  # [Hkv, NB, D]
    v_all = torch.cat([p["v"] for p in parts], 1)
    vc = torch.cat([p["cnt"] for p in parts])
    w_all = torch.cat([p["mom"][0] for p in parts], 1)  # [Hkv, NB, D]
    un_all = torch.cat(
        [p["mom"][1] if p.get("mom_u_is_norm", False) else p["mom"][1].norm(dim=-1) for p in parts],
        1,
    )  # [Hkv, NB]
    lam_all = torch.cat([p["mom"][2] for p in parts], 1)

    packed, q_bthd = _dispersion_packed_route(
        q,
        k_all,
        v_all,
        vc,
        (w_all, un_all, lam_all),
        forced,
        scale=scale,
        tau_q=tau_q,
        gamma=gamma,
        group_ranges=ranges,
        q_bthd_input=q_bthd_input,
        candidate_mask=cand,
        block_channel_input=owners,
    )
    out = {"_q_bthd": q_bthd}
    for p in parts:
        name = p["name"]
        if not p["eligible"] or not p["n_full"]:
            out[name] = None
            continue
        bits = slice_packed_group_columns(packed[0], p["off"], p["n_full"])
        out[name] = routes_from_packed_group_mask(
            bits, num_kv_blocks=p["n_full"], block_size=block, source=name
        )
    return out
