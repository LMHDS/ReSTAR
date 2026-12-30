"""Shared FlashAttention operands for source-conditional OSR anchors."""
import torch


def prepare_flash_residual_context(
    key_mean: torch.Tensor,
    value_mean: torch.Tensor,
    moment_w: torch.Tensor,
    log_counts: torch.Tensor,
    *,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare chunk-invariant Flash and QK/QW selector operands once."""

    dim = key_mean.shape[-1]
    key_mean = key_mean.to(torch.bfloat16)
    value_mean = value_mean.to(torch.bfloat16)
    moment_w = moment_w.to(torch.bfloat16)
    key_aug = torch.nn.functional.pad(key_mean, (0, 8))
    value_aug = torch.nn.functional.pad(value_mean, (0, 8))
    key_aug[..., dim] = (log_counts / float(scale)).to(torch.bfloat16)
    key_moment = torch.cat(
        (key_mean.transpose(-1, -2), moment_w.transpose(-1, -2)), dim=-1
    ).contiguous()
    return key_aug, value_aug, key_moment
