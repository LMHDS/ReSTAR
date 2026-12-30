"""Rank-one moments used by the INT2 cache and residual selector."""

import torch


def rank1_block_moments(k_tokens: torch.Tensor, v_tokens: torch.Tensor):
    """Estimate the key direction, value covariance and residual energies for RIQ.

    The first centered key seeds a single power iteration, matching the fused
    OSR source pooling kernel. The two block energies are used during cache
    fitting while the centered tokens are still available.
    """
    m = k_tokens.shape[-2]
    dk = k_tokens - k_tokens.mean(-2, keepdim=True)
    dv = v_tokens - v_tokens.mean(-2, keepdim=True)

    def _unit(x):
        return x / (x * x).sum(-1, keepdim=True).add(1e-12).sqrt()

    w = _unit(dk[..., 0, :])
    proj = torch.einsum("...md,...d->...m", dk, w)
    w = _unit(torch.einsum("...md,...m->...d", dk, proj) / m)
    proj = torch.einsum("...md,...d->...m", dk, w)
    lam = (proj * proj).mean(-1)
    u = torch.einsum("...md,...m->...d", dv, proj) / m
    k_trace = dk.square().sum(-1).mean(-1)
    v_trace = dv.square().sum(-1).mean(-1)
    return w, u, lam, k_trace, v_trace
