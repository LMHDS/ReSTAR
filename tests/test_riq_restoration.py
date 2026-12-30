"""Correctness gate for calibration-free INT2 V moment compensation.

Run with:
  bash deploy/sm90/run.sh python \
      tests/test_riq_restoration.py
"""
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["INFINITYSTAR_RIQ_RUNTIME_V_RMS"] = "1"
os.environ["INFINITYSTAR_RIQ_OSR_CENTERED_K"] = "1"
os.environ["INFINITYSTAR_OSR_SELECTOR_MATH"] = "residual_rms_maxchannel"

from restar.riq.fused_dequant import (  # noqa: E402
    decode_compact_pair, decode_history_current_pair, decode_pair,
)
from restar.riq.packed import (  # noqa: E402
    attach_route_metadata, encode_layer,
)


def main():
    B, H, S, D = 2, 8, 128, 128
    torch.manual_seed(7)
    k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k) * 2 + 0.3
    codebook = torch.tensor(
        [0.125, 0.375, 0.625, 0.875], device="cuda"
    ).expand(H, -1).contiguous()
    tiers = [2] * H
    ks = encode_layer(k, layer=0, side="k", tiers=tiers,
                      codebook=codebook, n_vis=S, store_pooled=False)
    vs = encode_layer(v, layer=0, side="v", tiers=tiers,
                      codebook=codebook, n_vis=S, store_pooled=False)
    attach_route_metadata(ks, vs, k, v)

    def block_mean(x):
        return x.float().view(B, H, 2, 64, D).mean(3)

    def block_rms(x):
        shaped = x.float().view(B, H, 2, 64, D)
        return torch.sqrt(
            ((shaped - block_mean(x).unsqueeze(3)) ** 2).mean((3, 4)))

    def check(tag, decoded_v):
        assert (block_mean(decoded_v) - block_mean(v)).abs().max() < 5e-3
        assert (block_rms(decoded_v) - block_rms(v)).abs().max() < 1e-3
        print(f"  {tag}: mean/RMS preserved")

    _, vd = decode_pair(ks, vs, codebook=codebook, dtype=torch.bfloat16)
    check("full", vd)

    block_map = torch.tensor([[0, 1]] * H, device="cuda", dtype=torch.int32)
    _, vc = decode_compact_pair(ks, vs, block_map, codebook=codebook)
    check("compact", vc.permute(0, 2, 1, 3))

    curk = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
    curv = torch.randn_like(curk)
    _, vj, _, _ = decode_history_current_pair(
        ks, vs, curk, curv, S, codebook=codebook)
    check("joint", vj[:, :S].permute(0, 2, 1, 3))
    print("all runtime INT2 moment-compensation checks passed")


if __name__ == "__main__":
    main()
