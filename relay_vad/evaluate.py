import json
import pickle

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from .dataset import VideoDataset, evaluation_to_device
from .determinism import seed_everything
from .model import Model
from .postprocess import (
    resample_feat_to_length,
    extract_segment_scores,
    reconstruct_scores,
)

LOCAL_WINDOW = 320
LOCAL_STRIDE = 16
LOCAL_POOL = 32
FRAMES_PER_SEGMENT = 16
MCR_PARAMETERS = {"ucf": (21, 0.45), "violence": (15, 0.25)}


def mcr_parameters(dataset):
    """Return the selected fixed post-processing parameters for a dataset."""
    try:
        return MCR_PARAMETERS[dataset]
    except KeyError as exc:
        raise ValueError(f"unsupported dataset for MCR: {dataset}") from exc


@torch.inference_mode()
def local_refinement(model, visual, text, global_scores):
    """320-segment windows, stride 16, pooled to 32; directional trust at 0.5."""
    length = visual.shape[2]
    if length <= LOCAL_WINDOW:
        return global_scores
    summed = torch.zeros(length, device=visual.device)
    count = torch.zeros_like(summed)
    starts = list(range(0, length - LOCAL_WINDOW + 1, LOCAL_STRIDE))
    if starts[-1] + LOCAL_WINDOW < length:
        starts.append(length - LOCAL_WINDOW)
    frames_per_pool = LOCAL_WINDOW // LOCAL_POOL
    for start in starts:
        v = resample_feat_to_length(visual[:, :, start : start + LOCAL_WINDOW], LOCAL_POOL)
        t = resample_feat_to_length(text[:, :, start : start + LOCAL_WINDOW], LOCAL_POOL)
        scores = extract_segment_scores(model(v, t))
        for j in range(LOCAL_POOL):
            lo, hi = start + j * frames_per_pool, start + (j + 1) * frames_per_pool
            summed[lo:hi] += scores[j]
            count[lo:hi] += 1.0
    local = global_scores.clone()
    covered = count > 0
    local[covered] = summed[covered] / count[covered]
    delta = local - global_scores
    trust = ((global_scores >= 0.5) & (delta > 0)) | ((global_scores < 0.5) & (delta < 0))
    return (global_scores + trust.float() * delta).clamp(0, 1)


@torch.inference_mode()
def predict(model, loader, device, fixed=False, dataset="ucf"):
    model.eval()
    predictions = {}
    for visual, text, names in loader:
        visual = evaluation_to_device(visual, device)
        text = evaluation_to_device(text, device)
        scores = extract_segment_scores(model(visual, text))
        if fixed:
            scores = local_refinement(model, visual, text, scores)
        values = scores.cpu().numpy()
        if fixed:
            radius, weight = mcr_parameters(dataset)
            values = reconstruct_scores(values, radius, weight)
        predictions[names[0]] = values
    return predictions


def metrics(predictions, ground_truth):
    """Original frame alignment: truncate/pad GT to 16 times segment count."""
    labels, values = [], []
    for name, scores in predictions.items():
        gt = np.asarray(ground_truth[name], dtype=np.float32)
        n = len(scores) * FRAMES_PER_SEGMENT
        gt = gt[:n] if len(gt) > n else np.pad(gt, (0, n - len(gt)), constant_values=(0, gt[-1]))
        labels.append(gt)
        values.append(np.repeat(scores, FRAMES_PER_SEGMENT))
    labels, values = np.concatenate(labels), np.concatenate(values)
    return dict(
        auc=float(roc_auc_score(labels, values)),
        ap=float(average_precision_score(labels, values)),
        far=float(np.mean(values[labels == 0] > 0.5)),
        videos=len(predictions),
        frames=len(labels),
    )


def load_model(args, checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Training-only text banks and cache paths are unnecessary at inference.
    from copy import copy

    inference_args = copy(args)
    inference_args.text_bank_path = None
    model = Model(inference_args)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def configure_evaluation(seed):
    # Use the same deterministic IEEE policy as training, including cuDNN.
    seed_everything(seed)


def evaluate(args, checkpoint, device, fixed):
    configure_evaluation(args.seed)
    model = load_model(args, checkpoint, device)
    loader = DataLoader(
        VideoDataset(
            args.test_list,
            args.visual_prefix,
            args.text_prefix,
            args.clip_dim,
            args.dataset,
            training=False,
        ),
        batch_size=1,
        num_workers=args.workers,
    )
    predictions = predict(model, loader, device, fixed, args.dataset)
    with open(args.gt_dic_path, "rb") as handle:
        ground_truth = pickle.load(handle)
    result = metrics(predictions, ground_truth)
    result["profile"] = "mcr_boundary_mean_20260905" if fixed else "raw"
    print(json.dumps(result))
