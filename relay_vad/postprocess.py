import numpy as np
import torch


def grayscale_closing_1d(scores: np.ndarray, radius: int = 3) -> np.ndarray:
    """Fill short temporal score holes with flat grayscale closing.

    Edge replication keeps the operator deterministic at video boundaries.
    The final maximum enforces the mathematical extensivity contract despite
    floating-point or boundary effects: closing(s) >= s elementwise.
    """
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    if radius < 0:
        raise ValueError(f"radius must be non-negative, got {radius}")
    if radius == 0 or s.size < 2:
        return s.copy()
    width = 2 * radius + 1
    padded = np.pad(s, (radius, radius), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    dilated = windows.max(axis=1)
    padded_dilated = np.pad(dilated, (radius, radius), mode="edge")
    dilated_windows = np.lib.stride_tricks.sliding_window_view(padded_dilated, width)
    closed = dilated_windows.min(axis=1).astype(np.float32, copy=False)
    return np.maximum(closed, s).astype(np.float32, copy=False)


def reconstruct_scores(scores, radius, weight):
    """Raise short low-score gaps by a fraction of the grayscale closing residual."""
    closed = grayscale_closing_1d(scores, radius)
    return np.clip(scores + weight * (closed - scores), 0, 1).astype(np.float32, copy=False)


def resample_feat_to_length(feat: torch.Tensor, target_length: int) -> torch.Tensor:
    """
    Linear bin-averaging resample along the T dimension (matches process_feat).

    Args:
        feat: Tensor of shape [B, ncrops, T_src, D]
        target_length: Desired length along dim=2

    Returns:
        Tensor of shape [B, ncrops, target_length, D]
    """
    T_src = feat.shape[2]
    if T_src == target_length:
        return feat
    r = torch.linspace(0, T_src, target_length + 1, device=feat.device)
    r_lo = r[:-1].long().clamp(0, T_src - 1)
    r_hi = r[1:].long().clamp(0, T_src)
    B, ncrops, _, D = feat.shape
    out = torch.zeros(B, ncrops, target_length, D, dtype=feat.dtype, device=feat.device)
    for i in range(target_length):
        lo = int(r_lo[i].item())
        hi = int(r_hi[i].item())
        if hi <= lo:
            out[:, :, i, :] = feat[:, :, lo, :]
        else:
            out[:, :, i, :] = feat[:, :, lo:hi, :].mean(dim=2)
    return out


def extract_segment_scores(raw_scores: torch.Tensor) -> torch.Tensor:
    """Evaluation and export process one video at a time."""
    return raw_scores[0, :, 0].float()
