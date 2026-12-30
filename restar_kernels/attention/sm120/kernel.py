# ReSTAR contributors modified this Sol-Attention file to configure grouped-query and exact attention.
"""SM120 kernel recipe."""

from .mainloop import OSRAttentionForwardSm120


def make_kernel(
    *,
    prefetch_first_exact_k: bool = True,
    prefetch_next_route_k: bool = True,
    qhead_per_kvhead: int = 1,
    exact_enabled: bool = True,
):
    return OSRAttentionForwardSm120(
        prefetch_first_exact_k=prefetch_first_exact_k,
        prefetch_next_route_k=prefetch_next_route_k,
        qhead_per_kvhead=qhead_per_kvhead,
        exact_enabled=exact_enabled,
    )


__all__ = ["make_kernel"]
