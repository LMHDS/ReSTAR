"""Resolve dense and sparse actions by clip, scale and layer."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DENSE = "dense"
SPARSE = "sparse"

ROLE_IMAGE = "image"
ROLE_FIRST = "first"
ROLE_LATER = "later"

SOURCE_HISTORY = "history"
SOURCE_CURRENT = "current"

DEFAULT_BLOCK_SIZE = 64
DEFAULT_DENSE_HISTORY_MAX_BLOCKS = 64


# --------------------------------------------------------------------------
# actions
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceAction:
    """What to do with one KV source (visual history, or current scale)."""

    backend: str = DENSE
    density: float = 1.0

    @property
    def is_sparse(self) -> bool:
        return self.backend == SPARSE

    @classmethod
    def from_doc(cls, doc: Optional[dict], *, default: "SourceAction" = None) -> "SourceAction":
        base = default if default is not None else cls()
        if not doc:
            return base
        backend = str(doc.get("backend", base.backend)).lower()
        if backend not in (DENSE, SPARSE):
            raise ValueError(f"unknown backend {backend!r} (expected 'dense' or 'sparse')")
        density = float(doc.get("density", base.density if backend == SPARSE else 1.0))
        if backend == SPARSE and not 0.0 < density <= 1.0:
            raise ValueError(f"density must be in (0, 1], got {density}")
        if doc.get("route", "fresh") != "fresh":
            raise ValueError("OSR computes a fresh route for each attention call")
        return cls(backend=backend, density=density)


@dataclass(frozen=True)
class ExecutionAction:
    """The compiled decision for one (clip, relative scale, layer) cell."""

    clip_role: str
    rel_scale: int
    layer: int
    history: SourceAction
    current: SourceAction
    query_chunk: Optional[int] = None
    reason: str = ""

    @property
    def any_sparse(self) -> bool:
        return self.history.is_sparse or self.current.is_sparse


DENSE_SOURCE = SourceAction()

# --------------------------------------------------------------------------
# topology: absolute scale_ind -> (clip, relative scale)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ScaleTopology:
    scale_ind: int
    clip_index: int  # -1 for the image-anchor ladder
    clip_role: str  # "image" | "first" | "later"
    rel_scale: int  # position inside its own ladder
    tokens: int
    grid: Tuple[int, int, int]


def build_topology(scale_schedule: Sequence[Sequence[int]]) -> List[ScaleTopology]:
    """Split a scale schedule into the image ladder plus one ladder per clip.

    A video clip is a maximal run of T>1 scales whose token count increases; the
    next clip is detected by the ladder restarting (token count drops). This is
    derived from the schedule rather than hardcoding si15/si30, which only hold
    for 720p/10s with a particular ``drop_720p_last_scale``.
    """
    out: List[ScaleTopology] = []
    clip_index = -1
    rel = -1
    prev_tokens = None
    for si, thw in enumerate(scale_schedule):
        T, H, W = (int(thw[0]), int(thw[1]), int(thw[2]))
        tokens = T * H * W
        if T <= 1:
            out.append(ScaleTopology(si, -1, ROLE_IMAGE, si, tokens, (T, H, W)))
            continue
        if prev_tokens is None or tokens <= prev_tokens:
            clip_index += 1
            rel = 0
        else:
            rel += 1
        prev_tokens = tokens
        role = ROLE_FIRST if clip_index == 0 else ROLE_LATER
        out.append(ScaleTopology(si, clip_index, role, rel, tokens, (T, H, W)))
    return out


# --------------------------------------------------------------------------
# the plan
# --------------------------------------------------------------------------


class ExecutionPlan:
    """Immutable lookup table compiled offline. ``lookup`` is the only hot call."""

    def __init__(self, doc: dict, source: Optional[str] = None):
        version = int(doc.get("version", 1))
        if version != 1:
            raise ValueError(f"unsupported execution-plan version {version}")
        self.source = source
        self.name = str(doc.get("name", "unnamed"))
        self.block_size = int(doc.get("block_size", DEFAULT_BLOCK_SIZE))
        if self.block_size != 64:
            raise ValueError("OSR requires block_size=64")
        self.pattern_granularity = int(doc.get("pattern_granularity", 1))
        if self.pattern_granularity != 1:
            raise ValueError("OSR requires pattern_granularity=1")
        self.dense_fallback_layers = frozenset(int(x) for x in doc.get("dense_fallback_layers", ()))
        self.dense_history_max_blocks = int(
            doc.get("dense_history_max_blocks", DEFAULT_DENSE_HISTORY_MAX_BLOCKS)
        )
        self.query_chunk = doc.get("query_chunk")
        self.query_chunk = None if self.query_chunk is None else int(self.query_chunk)

        clips = doc.get("clips", {}) or {}
        self._clips: Dict[str, Dict[int, dict]] = {}
        for role, entries in clips.items():
            self._clips[str(role)] = {int(rel): (entry or {}) for rel, entry in entries.items()}
        self._cache: Dict[Tuple[str, int, int], ExecutionAction] = {}

    # ---- construction ----------------------------------------------------

    @classmethod
    def load(cls, path) -> "ExecutionPlan":
        p = Path(path)
        with p.open("r") as fh:
            return cls(json.load(fh), source=str(p))

    @classmethod
    def all_dense(cls) -> "ExecutionPlan":
        return cls({"version": 1, "name": "all-dense"}, source="<all-dense>")

    # ---- lookup ----------------------------------------------------------

    def lookup(self, clip_role: str, rel_scale: int, layer: int) -> ExecutionAction:
        key = (clip_role, int(rel_scale), int(layer))
        hit = self._cache.get(key)
        if hit is None:
            hit = self._compile(*key)
            self._cache[key] = hit
        return hit

    def _compile(self, clip_role: str, rel_scale: int, layer: int) -> ExecutionAction:
        dense = ExecutionAction(
            clip_role=clip_role,
            rel_scale=rel_scale,
            layer=layer,
            history=DENSE_SOURCE,
            current=DENSE_SOURCE,
            query_chunk=self.query_chunk,
        )
        if clip_role == ROLE_IMAGE:
            return replace(dense, reason="image_anchor")
        if layer in self.dense_fallback_layers:
            return replace(dense, reason="dense_fallback_layer")
        entry = self._clips.get(clip_role, {}).get(rel_scale)
        if not entry:
            return replace(dense, reason="unplanned_scale")

        per_layer = (entry.get("per_layer") or {}).get(str(layer)) or {}
        hist_doc = dict(entry.get(SOURCE_HISTORY) or {})
        hist_doc.update(per_layer.get(SOURCE_HISTORY) or {})
        cur_doc = dict(entry.get(SOURCE_CURRENT) or {})
        cur_doc.update(per_layer.get(SOURCE_CURRENT) or {})

        history = SourceAction.from_doc(hist_doc)
        current = SourceAction.from_doc(cur_doc)
        chunk = entry.get("query_chunk", per_layer.get("query_chunk", self.query_chunk))
        return ExecutionAction(
            clip_role=clip_role,
            rel_scale=rel_scale,
            layer=layer,
            history=history,
            current=current,
            query_chunk=None if chunk is None else int(chunk),
            reason="plan" if (history.is_sparse or current.is_sparse) else "plan_dense",
        )


# --------------------------------------------------------------------------
# env loading (cached on path + mtime so an edited plan is picked up)
# --------------------------------------------------------------------------

_PLAN_CACHE: Dict[Tuple[str, float], ExecutionPlan] = {}

ENV_PLAN = "INFINITYSTAR_OSR_PLAN"


def load_plan_from_env() -> Optional[ExecutionPlan]:
    """Return the plan named by ``INFINITYSTAR_OSR_PLAN``, or None."""
    path = os.environ.get(ENV_PLAN, "").strip()
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{ENV_PLAN}={path!r} does not exist")
    key = (str(p.resolve()), p.stat().st_mtime)
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        plan = ExecutionPlan.load(p)
        _PLAN_CACHE.clear()
        _PLAN_CACHE[key] = plan
    return plan
