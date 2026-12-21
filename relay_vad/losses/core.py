import torch
import torch.nn.functional as F


def mil_loss(out, normal_labels, abnormal_labels, args):
    scores = torch.cat((out.score_normal, out.score_abnormal)).squeeze()
    labels = torch.cat((normal_labels, abnormal_labels)).to(scores.device)
    weights = args.abnormal_weight * labels + args.normal_weight * (1 - labels)
    classification = F.binary_cross_entropy(scores, labels, weight=weights)

    # Features are crop-major. Exclude padded candidates from each video mean.
    abnormal = out.features_abnormal
    valid = out.idx_abn_valid_mask
    crops = len(abnormal) // len(valid)
    mask = valid.repeat(crops, 1).unsqueeze(-1)
    mean = (abnormal * mask).sum(1) / mask.sum(1).clamp_min(1)
    abnormal_norm = torch.norm(mean, p=2, dim=1)
    normal_norm = torch.norm(out.features_normal.mean(1), p=2, dim=1)
    separation = ((torch.abs(100 - abnormal_norm) + normal_norm) ** 2).mean()
    return classification + args.alpha * separation
