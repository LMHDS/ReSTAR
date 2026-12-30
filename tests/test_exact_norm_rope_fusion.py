"""Correctness test for the bit-exact Q/K RMSNorm + RoPE fusion."""

import os

import torch

from infinity.models.basic_restar import FastRMSNorm
from infinity.utils.fast_qk_kernels import (
    exact_qk_rmsnorm_rope_inplace,
    rope_inplace,
    triton_available,
)


def test_exact_norm_rope_fusion() -> None:
    if not torch.cuda.is_available() or not triton_available():
        print("exact Q/K norm + RoPE fusion: SKIP (CUDA/Triton unavailable)")
        return

    torch.manual_seed(23)
    batch, length, q_heads, kv_heads, dim = 2, 513, 32, 8, 128
    q = torch.randn(
        batch, length, q_heads, dim, device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn(
        batch, length, kv_heads, dim, device="cuda", dtype=torch.bfloat16
    )
    angles = torch.randn(length, dim // 2, device="cuda", dtype=torch.float32)
    rope = torch.stack((angles.cos(), angles.sin()), dim=0)[
        :, None, None, None
    ]
    q_norm = FastRMSNorm(dim).cuda()
    k_norm = FastRMSNorm(dim).cuda()
    with torch.no_grad():
        q_norm.weight.copy_(torch.randn_like(q_norm.weight))
        k_norm.weight.copy_(torch.randn_like(k_norm.weight))

    q_ref, k_ref = q.clone(), k.clone()
    q_fused, k_fused = q.clone(), k.clone()
    old_chunk = os.environ.get("INFINITYSTAR_NORM_CHUNK_LEN")
    old_rows = os.environ.get("INFINITYSTAR_EXACT_QK_ROPE_BLOCK_ROWS")
    os.environ["INFINITYSTAR_NORM_CHUNK_LEN"] = "257"
    os.environ["INFINITYSTAR_EXACT_QK_ROPE_BLOCK_ROWS"] = "4"
    try:
        with torch.no_grad():
            q_norm.forward_inplace(q_ref)
            k_norm.forward_inplace(k_ref)
            assert rope_inplace(
                q_ref.transpose(1, 2), k_ref.transpose(1, 2), rope
            )
            assert exact_qk_rmsnorm_rope_inplace(
                q_fused,
                k_fused,
                q_norm.weight,
                k_norm.weight,
                q_norm.eps,
                k_norm.eps,
                rope,
            )
        torch.cuda.synchronize()
        assert torch.equal(q_ref, q_fused), (
            f"Q differs at {int((q_ref != q_fused).sum())} elements"
        )
        assert torch.equal(k_ref, k_fused), (
            f"K differs at {int((k_ref != k_fused).sum())} elements"
        )
    finally:
        if old_chunk is None:
            os.environ.pop("INFINITYSTAR_NORM_CHUNK_LEN", None)
        else:
            os.environ["INFINITYSTAR_NORM_CHUNK_LEN"] = old_chunk
        if old_rows is None:
            os.environ.pop("INFINITYSTAR_EXACT_QK_ROPE_BLOCK_ROWS", None)
        else:
            os.environ["INFINITYSTAR_EXACT_QK_ROPE_BLOCK_ROWS"] = old_rows
    print("exact Q/K norm + RoPE fusion: PASS")


if __name__ == "__main__":
    test_exact_norm_rope_fusion()
