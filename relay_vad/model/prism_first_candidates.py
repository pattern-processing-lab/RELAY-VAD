import torch


@torch.no_grad()
def select_candidates(key, prism, k, threshold):
    """Keep high PRISM scores in descending order, then append unseen MIL top-k."""
    if key.shape != prism.shape or not torch.isfinite(prism).all():
        raise ValueError("Expected finite PRISM scores matching the MIL grid")
    indices = torch.zeros_like(key, dtype=torch.long)
    valid = torch.zeros_like(key, dtype=torch.bool)
    for row in range(len(key)):
        order = torch.argsort(prism[row], descending=True, stable=True)
        high = order[prism[row, order] >= threshold]
        top = key[row].topk(k).indices
        selected = torch.cat((high, top[~torch.isin(top, high)]))
        indices[row, : len(selected)] = selected
        valid[row, : len(selected)] = True
    return indices, valid
