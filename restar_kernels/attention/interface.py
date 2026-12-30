# ReSTAR contributors modified this Sol-Attention file to dispatch explicit OSR routes and source-aware attention.
"""Architecture-dispatched attention kernel used by ReSTAR.

The implementation descends from OSR attention, while the explicit-route ABI,
source-fused correction path, dynamic SM90 shapes, and SM120 GQA path are the
ReSTAR executor.
"""

from __future__ import annotations

import os

import torch

from restar_kernels.runtime import resolve_arch

BLOCK_SIZE = 64
_compiled = {}


def _validate_inputs(q, k, v):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be 4-D [B, T, H, 128] tensors")
    if k.shape != v.shape:
        raise ValueError("k and v must share shape [B, T_kv, H_kv, 128]")
    if q.shape[0] != k.shape[0] or q.shape[3] != k.shape[3]:
        raise ValueError("q and k must share batch and head dimension")
    if q.shape[2] % k.shape[2]:
        raise ValueError(
            f"GQA requires q heads divisible by kv heads, got "
            f"{q.shape[2]}/{k.shape[2]}")
    if q.shape[1] == 0 or k.shape[1] == 0 or q.shape[3] != 128:
        raise ValueError("OSR attention requires T > 0 and head dimension 128")
    if any(x.dtype != torch.bfloat16 for x in (q, k, v)):
        raise TypeError("q, k, and v must use torch.bfloat16")
    if q.device.type != "cuda" or k.device != q.device or v.device != q.device:
        raise ValueError("q, k, and v must be on the same CUDA device")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("q, k, and v must be contiguous BTHD tensors")
    return tuple(torch.cuda.get_device_capability(q.device))


def _validate_cute(arch, logical_k_tokens, kv_splits):
    if arch != (9, 0) and kv_splits != 1:
        raise ValueError("kv_splits=2/4 is currently available on SM90 only")
    route_groups = ((logical_k_tokens + 63) // 64 + 63) // 64
    if kv_splits > route_groups:
        raise ValueError("each KV split must contain at least one N64 route group")


def _stream(device):
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def _to_cute_tensors(tensors):
    from .common import to_cute_tensor

    return [None if x is None else to_cute_tensor(x) for x in tensors]


def _pack_exact_route(exact: torch.Tensor) -> torch.Tensor:
    """Pack [B,Nq,H,Nkv] booleans into CuTe's signed Int32 words."""

    blocks = exact.shape[-1]
    words = (blocks + 31) // 32
    padded_blocks = words * 32
    if padded_blocks != blocks:
        exact = torch.nn.functional.pad(exact, (0, padded_blocks - blocks))
    bit = torch.arange(32, device=exact.device, dtype=torch.int64)
    packed = (
        exact.reshape(*exact.shape[:-1], words, 32).to(torch.int64)
        << bit
    ).sum(dim=-1)
    return packed.to(torch.int32).contiguous()


def _compile_sm90(
    key,
    tensors,
    scale,
    logical_k_tokens,
    physical_k_tokens,
    kv_splits,
    sink_range,
    stream,
    correction="zeroth",
    qhead_per_kvhead=1,
    dynamic_shapes=False,
    assume_full_k_exact_blocks=False,
    assume_full_route_groups=False,
):
    import cutlass.cute as cute

    from .sm90 import make_dynamic_kernel, make_kernel

    if dynamic_shapes:
        operator = make_dynamic_kernel(
            kv_splits,
            correction,
            qhead_per_kvhead=qhead_per_kvhead,
            assume_full_k_exact_blocks=assume_full_k_exact_blocks,
            assume_full_route_groups=assume_full_route_groups,
        )
    else:
        operator = make_kernel(
            logical_k_tokens,
            kv_splits,
            correction,
            qhead_per_kvhead=qhead_per_kvhead,
            physical_k_tokens=physical_k_tokens,
        )
    args = _to_cute_tensors(tensors)
    compiled = cute.compile(
        operator,
        *args,
        scale,
        sink_range,
        stream=stream,
        options="--enable-tvm-ffi",
    )
    _compiled[key] = compiled
    return compiled, args


def _sm90_shape_mode() -> str:
    """Return the SM90 recipe, retaining a safe static escape hatch."""

    # Hybrid is the production default: it keeps only alignment properties
    # that remove hot-loop masking, never concrete sequence extents.  On the
    # InfinityStar scale matrix this produces two recipes rather than dozens.
    mode = os.getenv("OSR_SM90_SHAPE_MODE", "hybrid").strip().lower()
    if mode not in ("static", "generic", "hybrid"):
        raise ValueError(
            "OSR_SM90_SHAPE_MODE must be static, generic, or hybrid"
        )
    return mode


def _sm90_dynamic_assumptions(
    mode: str,
    physical_k_tokens: int,
    logical_k_blocks: int,
) -> tuple[bool, bool]:
    """Choose at most four cheap shape classes for the hybrid recipe."""

    if mode != "hybrid":
        return False, False
    return (
        physical_k_tokens % BLOCK_SIZE == 0,
        logical_k_blocks % 64 == 0,
    )


def _compile_sm120(
    key,
    tensors,
    scale,
    sink_start_block,
    sink_end_block,
    stream,
    qhead_per_kvhead=1,
    exact_enabled=True,
):
    import cutlass.cute as cute

    from .sm120 import make_kernel

    operator = make_kernel(
        qhead_per_kvhead=qhead_per_kvhead,
        exact_enabled=exact_enabled,
    )
    args = _to_cute_tensors(tensors)
    compiled = cute.compile(
        operator,
        *args,
        scale,
        sink_start_block,
        sink_end_block,
        stream=stream,
        options="--enable-tvm-ffi",
    )
    _compiled[key] = compiled
    return compiled, args


def _osr_attention_cute(q, k, v, *, arch, scale, kv_splits, route, return_lse,
                        pooled_k, pooled_v, exact_block_map):
    from .preprocess import _reduce_kv

    batch, tokens, heads, _ = q.shape
    with torch.cuda.device(q.device):
        kc, vc = _reduce_kv(k, v) if pooled_k is None else (pooled_k, pooled_v)
        # The CuTe launch signature includes a threshold buffer even with
        # explicit masks. Only the externally supplied masks select blocks.
        threshold = torch.empty(
            (batch, (tokens + BLOCK_SIZE - 1) // BLOCK_SIZE, heads),
            device=q.device, dtype=torch.float32)
        logical_k_blocks = int(kc.shape[1])
        logical_k_tokens = (logical_k_blocks * BLOCK_SIZE
                            if exact_block_map is not None else int(k.shape[1]))
        # q's shape, not v's: under GQA there are more query heads than value
        # heads, and the query axis may be shorter than the KV cache
        output = torch.empty_like(q)
        lse = torch.empty(
            (batch, tokens, heads),
            device=q.device,
            dtype=torch.float32,
        )
        stream = _stream(q.device)
        sm90_shape_mode = None
        sm90_full_k_blocks = False
        sm90_full_route_groups = False
        if arch == (12, 0):
            sm120_exact_enabled = (
                os.getenv("OSR_SM120_EXACT_ENABLED", "1").strip() != "0"
            )
            # Every non-feature extent passed to CuTe is marked dynamic by
            # ``to_cute_tensor``.  The SM120 kernel reads mQ/mK/mKC/mRoute shapes
            # at run time, so specializing its cache key on Lq and Lkv merely
            # recompiles the same executable at every InfinityStar scale.  Keep
            # only the values that genuinely change generated code: the head
            # topology (qhead_per_kvhead), route mode and correction mode.
            key = (
                q.device.index,
                arch,
                heads // k.shape[2],
                kv_splits,
                exact_block_map is not None,
                "zeroth",
                sm120_exact_enabled,
            )
        elif arch == (9, 0):
            sm90_shape_mode = _sm90_shape_mode()
            if sm90_shape_mode == "static":
                key = (
                    q.device.index,
                    arch,
                    "static",
                    batch,
                    tokens,
                    heads,
                    k.shape[1],
                    k.shape[2],
                    kv_splits,
                    exact_block_map is not None,
                    "zeroth",
                )
            else:
                sm90_full_k_blocks, sm90_full_route_groups = (
                    _sm90_dynamic_assumptions(
                        sm90_shape_mode,
                        k.shape[1],
                        logical_k_blocks,
                    )
                )
                # CuTe marks every non-feature tensor extent dynamic.  The
                # generic Hopper mainloop derives B/Lq/Lkv, route groups and
                # final-block bounds from those runtime layouts, so these
                # extents must not fragment the compilation cache.
                key = (
                    q.device.index,
                    arch,
                    sm90_shape_mode,
                    heads // k.shape[2],
                    kv_splits,
                    exact_block_map is not None,
                    "zeroth",
                    sm90_full_k_blocks,
                    sm90_full_route_groups,
                )

        if arch == (9, 0):
            sink_range = 0
            tensors = [q, k, v, output, kc, vc, threshold, route, exact_block_map,
                       lse]
            if kv_splits > 1:
                tensors.extend(
                    [
                        torch.empty(
                            (batch, tokens, kv_splits * heads, 128),
                            device=q.device,
                            dtype=torch.bfloat16,
                        ),
                        torch.empty(
                            (batch, tokens, kv_splits * heads),
                            device=q.device,
                            dtype=torch.float32,
                        ),
                    ]
                )
            compiled = _compiled.get(key)
            if compiled is None:
                compiled, args = _compile_sm90(
                    key,
                    tensors,
                    scale,
                    # Routing traverses the original logical block axis while
                    # exact loads may address a compact physical KV tensor.
                    logical_k_tokens,
                    k.shape[1],
                    kv_splits,
                    sink_range,
                    stream,
                    "zeroth",
                    qhead_per_kvhead=heads // k.shape[2],
                    dynamic_shapes=sm90_shape_mode != "static",
                    assume_full_k_exact_blocks=sm90_full_k_blocks,
                    assume_full_route_groups=sm90_full_route_groups,
                )
            else:
                args = _to_cute_tensors(tensors)
            compiled(
                *args,
                scale,
                sink_range,
                stream=stream,
            )
        else:
            tensors = [q, k, v, output, kc, vc, threshold, lse,
                       route, exact_block_map]
            compiled = _compiled.get(key)
            if compiled is None:
                compiled, args = _compile_sm120(
                    key,
                    tensors,
                    scale,
                    0, 0,
                    stream,
                    qhead_per_kvhead=heads // k.shape[2],
                    exact_enabled=sm120_exact_enabled,
                )
            else:
                args = _to_cute_tensors(tensors)
            compiled(
                *args,
                scale,
                0, 0,
                stream=stream,
            )
    return (output, lse) if return_lse else output


def restar_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    route: torch.Tensor,
    scale: float | None = None,
    kv_splits: int = 1,
    return_lse: bool = False,
    pooled_k: torch.Tensor | None = None,
    pooled_v: torch.Tensor | None = None,
    exact_block_map: torch.Tensor | None = None,
):
    """Execute packed OSR masks with pooled correction on SM90 or SM120.

    Inputs are contiguous BF16 BTHD tensors. The optional natural-log LSE
    has shape [batch, tokens, heads] and is used for source merging.
    """
    arch = _validate_inputs(q, k, v)
    resolve_arch(os.getenv("OSR_KERNEL_ARCH", "auto"), capability=arch)
    if os.getenv("OSR_KERNEL_BACKEND", "auto") not in ("auto", "cute"):
        raise ValueError("Packed OSR attention requires the CuTe backend")
    if kv_splits not in (1, 2, 4):
        raise ValueError("kv_splits must be 1, 2, or 4")
    if (pooled_k is None) != (pooled_v is None):
        raise ValueError("pooled_k and pooled_v must be supplied together")
    if route.device != q.device:
        raise ValueError("The mask and query must share a device")
    logical_blocks = ((k.shape[1] + BLOCK_SIZE - 1) // BLOCK_SIZE
                      if pooled_k is None else int(pooled_k.shape[1]))
    route_words = (logical_blocks + 31) // 32
    want = (q.shape[0],
            (q.shape[1] + BLOCK_SIZE - 1) // BLOCK_SIZE,
            q.shape[2],
            route_words)
    if route.dtype != torch.int32 or tuple(route.shape) != want:
        raise ValueError(
            f"route must be int32 {want} "
            f"[batch, query blocks, query heads, ceil(kv blocks / 32)], got "
            f"{route.dtype} {tuple(route.shape)}")
    if not route.is_contiguous():
        raise ValueError("route must be contiguous")
    if exact_block_map is not None:
        map_want = (logical_blocks, k.shape[2])
        if (exact_block_map.dtype != torch.int32
                or tuple(exact_block_map.shape) != map_want
                or not exact_block_map.is_contiguous()):
            raise ValueError(f"exact_block_map must be contiguous int32 {map_want}")
        if pooled_k is None:
            raise ValueError("exact_block_map requires original pooled_k/pooled_v")
    scale = q.shape[-1] ** -0.5 if scale is None else float(scale)
    logical_k_tokens = logical_blocks * BLOCK_SIZE if exact_block_map is not None else k.shape[1]
    _validate_cute(arch, logical_k_tokens, kv_splits)
    return _osr_attention_cute(
        q, k, v, arch=arch, scale=scale, kv_splits=kv_splits, return_lse=return_lse,
        route=route, pooled_k=pooled_k, pooled_v=pooled_v, exact_block_map=exact_block_map)


__all__ = ["restar_attention"]
