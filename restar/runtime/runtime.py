"""Dispatch InfinityStar attention using the configured scale and layer plan."""

from __future__ import annotations
import os
from typing import Optional, Sequence, Tuple
import torch
from restar.runtime import source_sparse_attention as source_attention
from restar.runtime.attention_execution_plan import (
    SOURCE_CURRENT,
    SOURCE_HISTORY,
    ExecutionPlan,
    ScaleTopology,
    build_topology,
)
from restar.runtime.source_sparse_attention import SourceInputs

_TOPOLOGY: Optional[Tuple[int, Tuple[ScaleTopology, ...]]] = None


def topology(scale_schedule: Sequence[Sequence[int]]) -> Tuple[ScaleTopology, ...]:
    global _TOPOLOGY
    key = len(scale_schedule)
    if _TOPOLOGY is None or _TOPOLOGY[0] != key:
        _TOPOLOGY = (key, tuple(build_topology(scale_schedule)))
    return _TOPOLOGY[1]


def osr_forward(
    plan: ExecutionPlan,
    *,
    q: torch.Tensor,
    q_bthd: Optional[torch.Tensor] = None,
    k_visual: Optional[torch.Tensor],
    v_visual: Optional[torch.Tensor],
    k_text: Optional[torch.Tensor],
    v_text: Optional[torch.Tensor],
    k_current: torch.Tensor,
    v_current: torch.Tensor,
    scale: float,
    scale_ind: int,
    layer: int,
    scale_schedule,
) -> torch.Tensor:
    """Run one attention call under the offline plan. Returns [B, L_cur, Hq, D]."""
    topo = topology(scale_schedule)[scale_ind]
    action = plan.lookup(topo.clip_role, topo.rel_scale, layer)
    routes = {SOURCE_HISTORY: None, SOURCE_CURRENT: None}
    if action.any_sparse:
        from restar.runtime.osr_route import build_osr_routes

        hist_ok = bool(
            action.history.is_sparse
            and k_visual is not None
            and k_visual.shape[2] // plan.block_size > plan.dense_history_max_blocks
        )
        curr_ok = action.current.is_sparse
        if hist_ok or curr_ok:
            routes.update(
                build_osr_routes(
                    q=q,
                    k_visual=k_visual,
                    v_visual=v_visual,
                    k_text=k_text,
                    v_text=v_text,
                    k_current=k_current,
                    v_current=v_current,
                    q_bthd_input=q_bthd,
                    block=plan.block_size,
                    hist_eligible=hist_ok,
                    curr_eligible=curr_ok,
                    tau_q=float(os.environ.get("INFINITYSTAR_OSR_TAU", "1.6")),
                    gamma=float(os.environ.get("INFINITYSTAR_OSR_MASS_GUARD_GAMMA", "0.3")),
                    scale=scale,
                )
            )
    sources = SourceInputs(
        k_text=k_text,
        v_text=v_text,
        k_visual=k_visual,
        v_visual=v_visual,
        k_current=k_current,
        v_current=v_current,
    )
    return source_attention.execute(action, routes, q, sources, scale=scale, scale_ind=scale_ind)


def split_history_sources(k_hist, v_hist, n_visual: int):
    """Split concatenated history KV into (visual, text) zero-copy views.

    The model builds history as ``ref_sids + ref_text_scale_inds`` in that order,
    so the visual references are the prefix and ``n_visual`` is their total token
    count. Returns (k_vis, v_vis, k_txt, v_txt), any of which may be None.
    """
    if k_hist is None:
        return (None, None, None, None)
    total = int(k_hist.shape[2])
    n_visual = max(0, min(int(n_visual), total))
    k_vis = k_hist[:, :, :n_visual] if n_visual else None
    v_vis = v_hist[:, :, :n_visual] if n_visual else None
    k_txt = k_hist[:, :, n_visual:] if n_visual < total else None
    v_txt = v_hist[:, :, n_visual:] if n_visual < total else None
    return (k_vis, v_vis, k_txt, v_txt)
