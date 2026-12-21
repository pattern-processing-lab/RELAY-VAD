import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import default_collate


def collate_evaluation(batch):
    """Collate in the historical T,C layout with one copy, then expose C,T."""
    visual, text, names = default_collate(
        [
            (np.asarray(v).transpose(1, 0, 2), np.asarray(t).transpose(1, 0, 2), name)
            for v, t, name in batch
        ]
    )
    return visual.transpose(1, 2), text.transpose(1, 2), names


def evaluation_to_device(features, device):
    """Transfer B,C,T,D features with the archived T,C collation strides."""
    return features.transpose(1, 2).contiguous().to(device).transpose(1, 2)


# XD-Violence's own per-video code, hyphen-joined (e.g. "B2-0-0", "G-B2-B6").
# "A" (normal) and "0" (padding) carry no anomaly category. Matches the index
# order of XD_ANOMALY_ORDER in extractors/prism_prompts.py, cross-checked
# against the sibling repo LAP_self_build's XD_LABEL_MAP.
XD_LABEL_MAP = {
    "A": None,
    "0": None,
    "B1": "fighting",
    "B2": "shooting",
    "B4": "riot",
    "B5": "abuse",
    "B6": "car accident",
    "G": "explosion",
}


def process_feat(feat, length):
    """Original integer-bin mean pooling, including repeated short-video bins."""
    output = np.zeros((length, feat.shape[1]), dtype=np.float32)
    edges = np.linspace(0, len(feat), length + 1, dtype=np.int64)
    for i, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        output[i] = np.mean(feat[start:end], axis=0) if start != end else feat[start]
    return output


def video_label(dataset, category):
    if dataset == "ucf":
        return float(category.lower() != "normal")
    return float(any(XD_LABEL_MAP[token] is not None for token in category.split("-")))


def read_list(path):
    """id,category rows, in file order — order is load-bearing, never sort."""
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate video IDs")
    return rows


def _validate_training_arrays(visual, text, segments):
    if visual.shape[1] != segments or text.shape[1] != segments:
        raise ValueError(
            f"training features must have {segments} segments: "
            f"visual={visual.shape}, text={text.shape}"
        )


def _validate_score_cache(names, scores, segments, contains_test_annotations):
    """Reject invalid supervision once, when a training cache is opened."""
    if contains_test_annotations:
        raise ValueError("training score cache contains test annotations")
    if scores.shape != (len(names), segments):
        raise ValueError(
            f"score cache must have shape {(len(names), segments)}, got {scores.shape}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("score cache contains non-finite values")
    if len({str(name) for name in names}) != len(names):
        raise ValueError("score cache contains duplicate video IDs")


def _build_rows(list_path, visual_prefix, text_prefix, dataset):
    visual_prefix, text_prefix = Path(visual_prefix), Path(text_prefix)
    rows = []
    for row in read_list(list_path):
        vid = row["id"]
        rows.append(
            dict(
                id=vid,
                visual=str(visual_prefix / f"{vid}.npy"),
                text=str(text_prefix / f"{vid}_emb.npy"),
                label=video_label(dataset, row["category"]),
            )
        )
    return rows


class VideoDataset(Dataset):
    """Train: fixed grid; evaluation: native visual grid with aligned captions."""

    def __init__(
        self,
        list_path,
        visual_prefix,
        text_prefix,
        segments,
        dataset,
        label=None,
        training=True,
    ):
        rows = _build_rows(list_path, visual_prefix, text_prefix, dataset)
        self.rows = [r for r in rows if label is None or r["label"] == label]
        self.segments = segments
        self.training = training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        arrays = []
        for field in ("visual", "text"):
            array = np.load(row[field]).astype(np.float32)
            if array.ndim == 2:
                array = np.tile(array, (10, 1, 1))
            if self.training:
                array = np.stack([process_feat(crop, self.segments) for crop in array])
            arrays.append(array)
        visual, text = arrays
        if not self.training and text.shape[1] != visual.shape[1]:
            text = (
                F.interpolate(
                    torch.from_numpy(text).permute(0, 2, 1),
                    size=visual.shape[1],
                    mode="linear",
                    align_corners=True,
                )
                .permute(0, 2, 1)
                .numpy()
            )
        if self.training:
            _validate_training_arrays(visual, text, self.segments)
            return (
                visual,
                text,
                torch.tensor(float(row["label"])),
                row["id"],
            )
        return visual, text, row["id"]


class ScoreCache:
    """Aligned training-only PRISM or fused Teacher values, indexed by ID."""

    def __init__(self, path, segments):
        with np.load(path) as data:
            contains_test_annotations = bool(data["contains_test_annotations"])
            names = data["video_names"].astype(str)
            scores = data["scores"].astype(np.float32)
            available = (
                data["reference_available"]
                if "reference_available" in data
                else np.ones(len(names), dtype=bool)
            )
        _validate_score_cache(names, scores, segments, contains_test_annotations)
        self.index = {str(name): i for i, name in enumerate(names)}
        self.scores = scores
        self.available = available

    def batch(self, names, device, unavailable_value=None):
        indices = [self.index[name] for name in names]
        scores = torch.as_tensor(self.scores[indices], device=device)
        if unavailable_value is not None:
            available = torch.as_tensor(self.available[indices], device=device)
            scores = torch.where(available[:, None], scores, unavailable_value)
        return scores
