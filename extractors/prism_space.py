import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence
import numpy as np

REG_LAMBDA = 0.01
TEMP_B = 0.2


def l2_normalize_rows(values: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[None, :]
    if array.ndim != 2 or not np.isfinite(array).all():
        raise ValueError("Expected a finite one- or two-dimensional array")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= eps):
        raise ValueError("Cannot normalize a zero vector")
    return (array / norms).astype(np.float64, copy=False)


def low_rank_whiten(
    vectors: np.ndarray, reference_features: np.ndarray, regularization: float
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply (cov(reference)+lambda I)^(-1/2) without forming a D by D matrix."""
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError("regularization must be finite and positive")
    references = np.asarray(reference_features, dtype=np.float64)
    values = np.asarray(vectors, dtype=np.float64)
    was_vector = values.ndim == 1
    if was_vector:
        values = values[None, :]
    if references.ndim != 2 or values.ndim != 2 or values.shape[1] != references.shape[1]:
        raise ValueError("Reference and vector dimensions must agree")
    if len(references) < 2:
        raise ValueError("At least two reference features are required")
    centered = references - references.mean(axis=0, keepdims=True)
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    covariance_eigenvalues = singular_values**2 / (len(references) - 1)
    base = regularization ** (-0.5)
    corrections = (covariance_eigenvalues + regularization) ** (-0.5) - base
    projected = values @ vt.T
    whitened = base * values + projected * corrections[None, :] @ vt
    tolerance = (
        max(centered.shape)
        * np.finfo(np.float64).eps
        * (singular_values[0] if len(singular_values) else 0.0)
    )
    positive_eigenvalues = covariance_eigenvalues[singular_values > tolerance]
    diagnostics = {
        "reference_count": int(len(references)),
        "dimension": int(references.shape[1]),
        "effective_covariance_rank": int(np.sum(singular_values > tolerance)),
        "covariance_eigenvalue_max": float(covariance_eigenvalues.max(initial=0.0)),
        "covariance_eigenvalue_min_positive": float(
            positive_eigenvalues.min() if len(positive_eigenvalues) else 0.0
        ),
        "regularization": float(regularization),
    }
    return (whitened[0] if was_vector else whitened, diagnostics)


@dataclass(frozen=True)
class UnifiedPrismSpaces:
    """The two endpoints of one shared C3-PRISM scoring operator."""

    class_order: tuple[str, ...]
    center: np.ndarray
    raw_axes: np.ndarray
    whitened_axes: np.ndarray
    diagnostics: Mapping[str, Any]


@dataclass(frozen=True)
class UnifiedPrismParameters:
    """Dataset parameters for the shared scoring operator."""

    alpha: float
    beta: float


def aggregate_axis_logits(axis_logits: np.ndarray, temperature: float = TEMP_B) -> np.ndarray:
    logits = np.asarray(axis_logits, dtype=np.float64)
    if logits.ndim == 1:
        logits = logits[None, :]
    if logits.ndim != 2 or not np.isfinite(logits).all():
        raise ValueError("axis logits must be a finite one- or two-dimensional array")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    shifted = logits / temperature
    shifted -= shifted.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.sum(logits * weights, axis=1)


def build_unified_spaces(
    anchor_features: np.ndarray,
    anchor_categories: Sequence[str],
    class_order: Sequence[str],
    covariance_features: np.ndarray,
    regularization: float = REG_LAMBDA,
    normal_category: str = "Normal",
) -> UnifiedPrismSpaces:
    """Build unwhitened and covariance-whitened axes from identical anchors."""
    anchors = l2_normalize_rows(np.asarray(anchor_features, dtype=np.float64))
    categories = np.asarray(anchor_categories, dtype=str)
    covariance = l2_normalize_rows(np.asarray(covariance_features, dtype=np.float64))
    ordered = tuple((str(value) for value in class_order))
    if len(anchors) != len(categories):
        raise ValueError("anchor feature/category count mismatch")
    if not ordered or len(set(ordered)) != len(ordered):
        raise ValueError("class_order must be non-empty and unique")
    normal = anchors[categories == normal_category]
    if not len(normal):
        raise ValueError(f"anchor bank has no {normal_category!r} references")
    center = normal.mean(axis=0)
    prototypes = []
    class_counts: dict[str, int] = {}
    for category in ordered:
        values = anchors[categories == category]
        if not len(values):
            raise ValueError(f"anchor bank has no {category!r} references")
        prototypes.append(values.mean(axis=0))
        class_counts[category] = int(len(values))
    deltas = np.stack(prototypes) - center[None, :]
    raw_axes = l2_normalize_rows(deltas).T
    whitened, whitening = low_rank_whiten(deltas, covariance, regularization)
    whitened_axes = l2_normalize_rows(whitened).T
    raw_to_white_cosine = np.sum(raw_axes * whitened_axes, axis=0)
    return UnifiedPrismSpaces(
        class_order=ordered,
        center=center.astype(np.float64),
        raw_axes=raw_axes.astype(np.float64),
        whitened_axes=whitened_axes.astype(np.float64),
        diagnostics={
            **whitening,
            "normal_category": normal_category,
            "anchor_reference_count": int(len(anchors)),
            "covariance_reference_count": int(len(covariance)),
            "anchor_class_counts": class_counts,
            "raw_to_whitened_axis_cosine": raw_to_white_cosine.tolist(),
            "raw_to_whitened_axis_cosine_mean": float(raw_to_white_cosine.mean()),
            "raw_to_whitened_axis_cosine_min": float(raw_to_white_cosine.min()),
        },
    )


def score_hidden_endpoints(
    hidden: np.ndarray, spaces: UnifiedPrismSpaces, temperature: float = TEMP_B
) -> tuple[np.ndarray, np.ndarray]:
    features = l2_normalize_rows(np.asarray(hidden, dtype=np.float64))
    centered = features - spaces.center[None, :]
    raw = aggregate_axis_logits(centered @ spaces.raw_axes, temperature)
    whitened = aggregate_axis_logits(centered @ spaces.whitened_axes, temperature)
    return (raw, whitened)


def interpolate_covariance_residual(
    raw_scores: np.ndarray, whitened_scores: np.ndarray, alpha: float
) -> np.ndarray:
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    raw = np.asarray(raw_scores, dtype=np.float64)
    whitened = np.asarray(whitened_scores, dtype=np.float64)
    if raw.shape != whitened.shape:
        raise ValueError("raw and whitened score shapes differ")
    return raw + alpha * (whitened - raw)


def subtract_prompt_null_location(
    scores: np.ndarray,
    prompt_ids: np.ndarray,
    prompt_names: Sequence[str],
    null_scores: Mapping[str, np.ndarray],
    beta: float,
) -> np.ndarray:
    """Apply the same prompt-conditional median correction on every dataset."""
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and non-negative")
    adjusted = np.asarray(scores, dtype=np.float64).copy()
    ids = np.asarray(prompt_ids)
    if adjusted.shape != ids.shape:
        raise ValueError("score and prompt-id shapes differ")
    for prompt_id, name in enumerate(prompt_names):
        if name not in null_scores:
            raise KeyError(f"No null distribution for prompt {name!r}")
        reference = np.asarray(null_scores[name], dtype=np.float64)
        if reference.ndim != 1 or not len(reference) or (not np.isfinite(reference).all()):
            raise ValueError(f"Invalid null distribution for prompt {name!r}")
        adjusted[ids == prompt_id] -= beta * float(np.median(reference))
    return adjusted


def apply_unified_operator(
    raw_scores: np.ndarray,
    whitened_scores: np.ndarray,
    prompt_ids: np.ndarray,
    prompt_names: Sequence[str],
    raw_null_scores: Mapping[str, np.ndarray],
    whitened_null_scores: Mapping[str, np.ndarray],
    alpha: float,
    beta: float,
) -> np.ndarray:
    """Apply the complete dataset-agnostic alpha/beta scoring pipeline."""
    if set(raw_null_scores) != set(whitened_null_scores):
        raise ValueError("raw and whitened null prompt sets differ")
    scores = interpolate_covariance_residual(raw_scores, whitened_scores, alpha)
    null_scores = {
        name: interpolate_covariance_residual(
            raw_null_scores[name], whitened_null_scores[name], alpha
        )
        for name in raw_null_scores
    }
    return subtract_prompt_null_location(scores, prompt_ids, prompt_names, null_scores, beta)
