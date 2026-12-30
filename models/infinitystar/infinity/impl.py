"""Select the upstream or ReSTAR modules once per process.

The upstream modules use the original filenames. Accelerated modules use
the _restar suffix. Set INFINITYSTAR_BASELINE=1 before importing to load
the upstream model. Both variants register the same timm factory names,
so use separate processes when switching implementations.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

ENV_BASELINE = "INFINITYSTAR_BASELINE"

BASELINE = "baseline"
RESTAR_NAME = "restar"

RESTAR: bool = os.environ.get(ENV_BASELINE, "0") != "1"


def impl_name() -> str:
    return RESTAR_NAME if RESTAR else BASELINE


def require_restar(what: str) -> None:
    """Guard for anything that only exists in the ReSTAR implementation."""
    if not RESTAR:
        raise RuntimeError(
            f"{what} is a ReSTAR feature and cannot run under "
            f"{ENV_BASELINE}=1 (the upstream baseline). Unset {ENV_BASELINE} "
            f"or drop {what}."
        )


# --------------------------------------------------------------------------
# argument normalization
# --------------------------------------------------------------------------

_NORMALIZED = set()


def normalize_args_for_model_impl(args):
    """Translate ReSTAR-convention args into upstream convention.

    ReSTAR counts context scales from zero. The upstream schedule starts
    at one and interprets zero as a request for all previous scales.
    Translate before schedule construction to keep the history identical.
    """
    if RESTAR or args is None:
        return args
    raw = getattr(args, "context_from_largest_no", None)
    num_scales = int(getattr(args, "context_num_scales", 1) or 1)
    if num_scales != 1:
        raise RuntimeError(
            f"context_num_scales={num_scales} references several scales per clip, "
            f"which upstream's schedule cannot express. It is a ReSTAR "
            f"feature; do not run it under {ENV_BASELINE}=1."
        )
    if raw is not None:
        args.context_from_largest_no = int(raw) + 1
        key = id(args)
        if key not in _NORMALIZED:
            _NORMALIZED.add(key)
            print(f"[impl] baseline: context_from_largest_no {raw} -> "
                  f"{args.context_from_largest_no} (0-based restar -> 1-based upstream)")
    return args


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------

_SCHEDULE_IMPL: Optional[str] = None


def record_schedule_impl(module_name: str) -> None:
    """Called by the schedule dispatcher with the module it actually selected."""
    global _SCHEDULE_IMPL
    _SCHEDULE_IMPL = module_name


def _model_modules():
    """The modules the model is really built from, not what sys.modules holds.

    Presence in ``sys.modules`` proves nothing: a tool may import a helper from
    the other implementation without the model using it. The authoritative answer
    is where the ``Infinity`` class and its attention block actually come from.
    """
    pkg = sys.modules.get("infinity.models")
    infinity_cls = getattr(pkg, "Infinity", None) if pkg else None
    infinity_mod = getattr(infinity_cls, "__module__", None)
    basic_mod = None
    if infinity_mod:
        block = getattr(sys.modules.get(infinity_mod), "SelfAttnBlock", None)
        basic_mod = getattr(block, "__module__", None)
    return basic_mod, infinity_mod


def _sha256(path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def manifest(args=None) -> dict:
    """What this process is actually running. Record it with every result.

    Reports the modules that were really imported, not what was intended: an
    implementation mix-up shows up here as a `_restar` module under
    `model_impl: baseline`, which is exactly the failure this guards against.
    """
    plan = os.environ.get("INFINITYSTAR_OSR_PLAN", "").strip() or None
    basic_mod, infinity_mod = _model_modules()
    m = {
        "model_impl": impl_name(),
        "basic_module": basic_mod,
        "infinity_module": infinity_mod,
        "schedule_module": _SCHEDULE_IMPL,
        "restar_plan": plan,
        "restar_plan_sha256": _sha256(plan) if plan else None,
        "git_commit": _git_commit(),
        # Record the architecture passed to FlashInfer for kernel dispatch.
        "flashinfer_cuda_arch_list": os.environ.get("FLASHINFER_CUDA_ARCH_LIST") or None,
    }
    if args is not None:
        m["context_from_largest_no_effective"] = getattr(args, "context_from_largest_no", None)
        m["context_num_scales"] = getattr(args, "context_num_scales", None)
    return m


def check_manifest(m: dict) -> None:
    """Assert the process is internally consistent. Raises on any mix-up.

    Only modules that were actually resolved are checked -- ``None`` means the
    model or schedule has not been built yet, which is normal at startup.
    """
    impl = m["model_impl"]
    mods = [p for p in (m.get("basic_module"), m.get("infinity_module"),
                        m.get("schedule_module")) if p]
    if impl == RESTAR_NAME:
        bad = [p for p in mods if not p.endswith("_restar")]
        if bad:
            raise RuntimeError(f"restar run is built from baseline modules: {bad}")
    else:
        bad = [p for p in mods if p.endswith("_restar")]
        if bad:
            raise RuntimeError(f"baseline run is built from ReSTAR modules: {bad}")
        if m.get("restar_plan"):
            raise RuntimeError(
                f"baseline run has INFINITYSTAR_OSR_PLAN={m['restar_plan']}; "
                "The baseline model "
                "cannot execute it")


def print_manifest(args=None, *, check: bool = True) -> dict:
    m = manifest(args)
    if check:
        check_manifest(m)
    print("[manifest] " + json.dumps(m))
    return m
