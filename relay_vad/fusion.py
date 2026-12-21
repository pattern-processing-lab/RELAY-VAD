import numpy as np


def rank01(values):
    """Global average-tie rank, exactly matching the reference float32 boundary."""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(array) == 1:
        return np.full(1, 0.5, dtype=np.float32)
    order = np.argsort(array, kind="stable")
    sorted_values = array[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(array)]
    ranks = np.empty(len(array), dtype=np.float64)
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start + end - 1) / 2.0
    return (ranks / float(len(array) - 1)).astype(np.float32)


def shared_target(lap, prism, labels, prism_weight=0.2):
    """Fuse all-video inputs on anomaly rows, preserving raw normal LAP."""
    lap, prism = np.asarray(lap, np.float32), np.asarray(prism, np.float32)
    labels = np.asarray(labels)
    if lap.ndim != 2 or prism.shape != lap.shape or labels.shape != (len(lap),):
        raise ValueError("Expected matching all-video score grids and one label per video")
    if (
        not np.isin(labels, [0, 1]).all()
        or not np.isfinite(lap).all()
        or not np.isfinite(prism).all()
    ):
        raise ValueError("Scores must be finite and labels must be binary")
    if not 0 <= prism_weight <= 1:
        raise ValueError("PRISM weight must be between zero and one")
    anomaly = labels == 1
    output = lap.copy()
    if anomaly.any():
        output[anomaly] = ranked_fusion(
            lap[anomaly], prism[anomaly], prism_weight
        )
    return output


def ranked_fusion(lap, prism, prism_weight):
    """Fuse ranks linearly.

    Preserve the published linear control's float32 Teacher-rank product and
    float64 semantic-rank product before the final float32 rank boundary.
    """
    lap_rank = rank01(lap).reshape(lap.shape)
    prism_rank = rank01(prism).reshape(prism.shape).astype(np.float64)
    fused = prism_weight * prism_rank + (1 - prism_weight) * lap_rank
    return rank01(fused).reshape(fused.shape)


def fuse(lap_path, prism_path, output):
    with np.load(lap_path) as data:
        assert not bool(data["contains_test_annotations"])
        names, lap, labels = data["video_names"], data["scores"], data["labels"]
    with np.load(prism_path) as data:
        assert not bool(data["contains_test_annotations"])
        assert np.array_equal(names, data["video_names"]), "PRISM/LAP video order differs"
        prism = data["scores" if "scores" in data else "qwen_scores"]
        if "reference_available" in data and not data["reference_available"].all():
            raise ValueError("Fusion requires complete PRISM references")
    target = shared_target(lap, prism, labels, 0.2)
    assert np.isfinite(target).all()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        np.savez(
            handle,
            video_names=names,
            scores=target,
            labels=labels,
            target_length=target.shape[1],
            contains_test_annotations=False,
            role="training_only_dense_teacher",
            prism_weight=0.2,
            lap_weight=0.8,
            lap_members=1,
            rank_population="anomaly",
            fusion_transform="linear",
        )
