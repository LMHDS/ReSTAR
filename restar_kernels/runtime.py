"""GPU selection without importing either architecture's compiled kernels."""
from __future__ import annotations

SUPPORTED = {(9, 0): "sm90", (12, 0): "sm120"}


def normalize_arch(name: str) -> str:
    name = name.lower().replace("_", "").replace("-", "")
    if name not in ("auto", "sm90", "sm120"):
        raise ValueError(f"Expected auto, sm90 or sm120; got {name!r}")
    return name


def resolve_arch(requested="auto", *, capability=None, device=None) -> str:
    requested = normalize_arch(requested)
    if capability is None:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; select a CUDA-enabled Python environment")
        capability = torch.cuda.get_device_capability(device)
    capability = tuple(capability)
    if capability not in SUPPORTED:
        raise RuntimeError(f"Release supports SM90 and SM120; detected {capability}")
    detected = SUPPORTED[capability]
    if requested != "auto" and requested != detected:
        raise RuntimeError(f"Requested {requested}, but selected GPU is {detected}")
    return detected
