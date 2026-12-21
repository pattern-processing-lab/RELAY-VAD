import torch
import torch.nn.functional as F


def gather_crop_features(features, indices, valid_mask=None):
    """Gather B,K indices from C,B,T,D features, returning crop-major (C*B),K,D.

    Keep the per-crop gather and concatenation order for gradient parity.
    """
    feature_indices = indices.unsqueeze(-1).expand(-1, -1, features.shape[-1])
    selected = torch.zeros(0, device=features.device)
    for crop in features:
        values = torch.gather(crop, 1, feature_indices)
        if valid_mask is not None:
            values = values * valid_mask.unsqueeze(-1)
        selected = torch.cat((selected, values))
    return selected


@torch.no_grad()
def calculate_abn(abn_bank, inputs):
    inputs = inputs.unsqueeze(2).repeat(1, 1, len(abn_bank), 1)
    similarity = F.cosine_similarity(inputs, abn_bank.unsqueeze(0), dim=-1).max(dim=-1).values
    std, mean = torch.std_mean(similarity)
    return (similarity > mean + std).to(similarity.dtype).unsqueeze(-1)


def calculate_triplet(
    normal_feature,
    normal_score,
    abnormal_feature,
    abnormal_score,
    capacity,
    abn_index,
):
    A, B, C, D = abnormal_feature.size()
    normal_feature = normal_feature.permute(1, 2, 0, 3).reshape(B * C, -1)
    abnormal_feature = abnormal_feature.permute(1, 2, 0, 3).reshape(B * C, -1)
    _, anc_index = torch.topk(normal_score.view(-1, 1), capacity, dim=0, largest=False)
    _, pos_index = torch.topk(abnormal_score.view(-1, 1), capacity, dim=0, largest=False)
    negative_key = abnormal_score * abn_index
    _, neg_index = torch.topk(negative_key.view(-1, 1), capacity, dim=0, largest=True)
    anc_feature = normal_feature[anc_index]
    pos_feature = abnormal_feature[pos_index]
    neg_feature = abnormal_feature[neg_index]
    return (anc_feature, pos_feature, neg_feature)


def apply_mil_selector_dropout(rank_key, dropout):
    return rank_key * dropout(torch.ones_like(rank_key))
