"""Single-source OSR math used in the Wan2.2 density-matched experiment."""
import torch
from restar.ops.osr_fused_cost import fused_source_pool_rank1
from restar.runtime.osr_route import _dispersion_packed_route
from restar_kernels.attention import restar_attention

_layouts = {}
def make_route(q, k, v, tau, scale=None):
    assert q.shape == k.shape == v.shape and q.shape[0] == 1
    n = k.shape[1]; nb = (n+63)//64; full = n//64
    key = (n, q.device)
    if key not in _layouts:
        ids = torch.arange(nb, device=q.device)
        forced = ids >= full
        owners = (~forced).int()
        _layouts[key] = forced, owners
    forced, owners = _layouts[key]
    km, vm, counts, nfull, (w, u, lam) = fused_source_pool_rank1(
        k.transpose(1, 2), v.transpose(1, 2), 64)
    assert nfull == full
    packed, _ = _dispersion_packed_route(
        q.transpose(1, 2), km, vm, counts, (w, u.norm(dim=-1), lam), forced,
        scale=scale, tau_q=tau, gamma=0.3, group_ranges=[(0, full)], q_bthd_input=q,
        candidate_mask=~forced, block_channel_input=owners)
    return packed.contiguous()

def sparse(q, k, v, method, tau, scale=None):
    q, k, v = (x.to(torch.bfloat16).contiguous() for x in (q, k, v))
    assert method == 'osr', method
    route = make_route(q, k, v, tau, scale)
    out = restar_attention(q, k, v, scale=scale, route=route)
    return out

def unpack(route, n):
    return ((route.to(torch.int64)[..., None] >> torch.arange(32, device=route.device)) & 1).bool().flatten(-2)[..., :(n+63)//64]
