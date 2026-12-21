from typing import NamedTuple

import torch


class TrainForwardOutput(NamedTuple):
    score_abnormal: torch.Tensor
    score_normal: torch.Tensor
    features_abnormal: torch.Tensor
    features_normal: torch.Tensor
    scores: torch.Tensor
    abn_smooth_loss: torch.Tensor
    triplet_loss: torch.Tensor
    idx_abn_valid_mask: torch.Tensor


class ScoringOutput(NamedTuple):
    """Shared scoring tensors consumed by inference and training supervision."""

    features: torch.Tensor
    scores: torch.Tensor
