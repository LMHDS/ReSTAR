"""Correctness checks for the fused natural-LSE state merge."""

import os

os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")

import torch

from restar.ops.split_kv_attention import (
    _merge_attention_states_flashinfer_in_place,
    _merge_attention_states_torch_in_place,
)


def _relative_l2(value, reference):
    value = value.float()
    reference = reference.float()
    return float((value - reference).norm() / reference.norm().clamp_min(1e-12))


def test_flashinfer_merge_converts_natural_lse():
    generator = torch.Generator(device="cuda").manual_seed(2026)
    shape = (2, 1024, 8, 128)
    current = torch.randn(
        shape, generator=generator, device="cuda", dtype=torch.bfloat16
    )
    other = torch.randn_like(current)
    current_lse = torch.randn(
        (2, 8, 1024), generator=generator, device="cuda", dtype=torch.float32
    ).mul_(3.0)
    other_lse = torch.randn_like(current_lse).mul_(3.0)

    eager_out, eager_lse = current.clone(), current_lse.clone()
    fused_out, fused_lse = current.clone(), current_lse.clone()
    _merge_attention_states_torch_in_place(
        eager_out, eager_lse, other.clone(), other_lse.clone()
    )
    assert _merge_attention_states_flashinfer_in_place(
        fused_out, fused_lse, other.clone(), other_lse.clone()
    )
    torch.cuda.synchronize()

    # The two BF16 output paths round in a different order, while their fp32
    # LSE should agree to numerical precision after log2 -> natural conversion.
    assert _relative_l2(fused_out, eager_out) < 5e-3
    assert float((fused_lse - eager_lse).abs().max()) < 2e-5
    assert torch.isfinite(fused_out).all()
    assert torch.isfinite(fused_lse).all()

    # Check the fused result against an independent fp32 analytic merge.
    maximum = torch.maximum(current_lse, other_lse)
    weight_current = torch.exp(current_lse - maximum)
    weight_other = torch.exp(other_lse - maximum)
    denominator = weight_current + weight_other
    oracle = (
        current.float() * weight_current.permute(0, 2, 1).unsqueeze(-1)
        + other.float() * weight_other.permute(0, 2, 1).unsqueeze(-1)
    ) / denominator.permute(0, 2, 1).unsqueeze(-1)
    assert _relative_l2(fused_out, oracle) < 3e-3
    oracle_lse = maximum + denominator.log()
    assert float((fused_lse - oracle_lse).abs().max()) < 2e-5


if __name__ == "__main__":
    test_flashinfer_merge_converts_natural_lse()
    print("fused attention-state merge: PASS")
