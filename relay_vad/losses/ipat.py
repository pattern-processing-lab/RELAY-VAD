import torch
import torch.nn.functional as F

_EPS = 1e-06


def apply_temperature(scores: torch.Tensor, temp: float) -> torch.Tensor:
    """Differentiable twin of infer.apply_temperature_to_scores.

    Accepts probability-like scores in (0, 1). Converts to logits, divides by
    temperature, and re-sigmoids. T=1.0 is an identity.
    """
    if temp == 1.0:
        return scores
    s = scores.clamp(_EPS, 1.0 - _EPS)
    logits = torch.log(s / (1.0 - s))
    return torch.sigmoid(logits / float(temp))


def sliding_smooth(scores: torch.Tensor, kappa: int) -> torch.Tensor:
    """Differentiable twin of infer.sliding_window_smooth with replicate pad.

    Args:
        scores: [B, T] per-snippet scores
        kappa: window size >= 1

    Returns:
        [B, T] smoothed scores
    """
    if kappa <= 1:
        return scores
    kappa = int(kappa)
    x = scores.unsqueeze(1)
    kernel = torch.ones(1, 1, kappa, device=scores.device, dtype=scores.dtype) / kappa
    pad = kappa // 2
    x_pad = F.pad(x, (pad, pad), mode="replicate")
    smoothed = F.conv1d(x_pad, kernel)
    if smoothed.shape[-1] != scores.shape[-1]:
        smoothed = smoothed[..., : scores.shape[-1]]
    return smoothed.squeeze(1)


def compute_ipat_loss(scores, kappa, temp):
    calibrated = sliding_smooth(apply_temperature(scores, temp), kappa)
    return (calibrated - scores.detach()).abs().mean()
