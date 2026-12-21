import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from extractors.prism import (
    MODEL_ID,
    MODEL_REVISION,
    QwenEncoder,
    load_training_hidden,
    video_prompt,
)
from extractors.prism_prompts import ANOMALY_ORDER, XD_ANOMALY_ORDER, XD_CATEGORY_OBSERVABLES
from extractors.prism_space import build_unified_spaces, score_hidden_endpoints
from relay_vad.dataset import read_list, process_feat, ScoreCache, XD_LABEL_MAP


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def save_npz(path, **payload):
    """Publish a complete file without replacing an existing artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **payload)
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def category_for(row, dataset):
    if dataset == "ucf":
        return row["category"]
    lookup = {k.lower(): k for k in XD_CATEGORY_OBSERVABLES}
    names = [
        lookup[XD_LABEL_MAP[c]] for c in row["category"].split("-") if XD_LABEL_MAP[c] is not None
    ]
    # Prompt builders use dataset taxonomy order, not filename code order.
    return "+".join(k for k in XD_CATEGORY_OBSERVABLES if k in names) or "Normal"


def category_arg(category, dataset):
    return category.split("+") if dataset == "xd" else category


def read_recipe(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    if (
        config["model"] != MODEL_ID
        or config["model_revision"] != MODEL_REVISION
        or config["pooling"] != "score"
    ):
        raise ValueError("This builder requires the audited native score-pooling protocol")
    config["output"] = str((path.parent / config["output"]).resolve())
    for ds in config["datasets"].values():
        for key in ("train_list", "data_config", "hidden", "anchors", "covariance", "null_plan"):
            ds[key] = str((path.parent / ds[key]).resolve())
        if (
            not np.isfinite([ds["tau"], ds["alpha"], ds["beta"]]).all()
            or ds["tau"] <= 0
            or ds["beta"] < 0
        ):
            raise ValueError("Invalid PRISM parameters")
    return config


def prepare(config, digest):
    """Build (or validate) each dataset's manifest.json describing PRISM training rows."""
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    _ensure_protocol(output, config, digest)
    for dataset, ds in config["datasets"].items():
        _prepare_dataset_manifest(dataset, ds, output, digest, config["normal_null"])


def _ensure_protocol(output, config, digest):
    """Write protocol.json on first run, or confirm this output belongs to this config."""
    protocol = output / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text())["config_sha256"] != digest:
            raise ValueError("Output belongs to a different config")
    else:
        save_json(
            protocol, dict(config_sha256=digest, config=config, contains_test_annotations=False)
        )


def _collect_dataset_rows(ds, dataset):
    """Read the training list, validate each cached hidden state, and hash available rows."""
    rows, missing = [], []
    for row in read_list(ds["train_list"]):
        row = dict(row, category_code=row["category"], category=category_for(row, dataset))
        row["label"] = int(row["category"] != "Normal")
        path = Path(ds["hidden"]) / (row["id"] + ".npz")
        row["hidden"] = str(path)
        row["available"] = path.exists()
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                actual = str(data["category"])
                # Require the exact annotation-derived prompt condition.
                if set(actual.split("+")) != set(row["category"].split("+")):
                    raise ValueError(f"Annotation/category mismatch: {path}")
                row["category"] = actual
                row["video"] = str(data["video_path"])
                row["segments"] = int(data["hidden_features"].shape[0])
            load_training_hidden(
                path, dict(id=row["id"], category=category_arg(actual, dataset)), dataset
            )
            row["sha256"] = sha(path)
        else:
            missing.append(row["id"])
        rows.append(row)
    return rows, missing


def _collect_null_rows(ds, rows, null_config):
    """Validate the shared null-window plan and resolve it against this dataset's rows."""
    with np.load(ds["null_plan"], allow_pickle=False) as plan:
        names = plan["video_names"].astype(str).tolist()
        indices = plan["segment_indices"].astype(int).tolist()
        if (
            int(plan["seed"]) != null_config["seed"]
            or len(set(names)) != null_config["videos"]
            or set(Counter(names).values()) != {null_config["clips_per_video"]}
        ):
            raise ValueError("Null plan does not match the common sampling recipe")
    by_name = {r["id"]: r for r in rows}
    null_rows = []
    for name, index in zip(names, indices):
        row = by_name[name]
        if row["label"] or not row["available"] or not 0 <= index < row["segments"]:
            raise ValueError("Invalid normal-training null window")
        null_rows.append(dict(id=name, video=row["video"], segment=index))
    return null_rows


def _prepare_dataset_manifest(dataset, ds, output, digest, null_config):
    """Skip if a manifest already exists; otherwise collect and write dataset + null rows."""
    directory = output / dataset
    directory.mkdir(exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        return
    rows, missing = _collect_dataset_rows(ds, dataset)
    null_rows = _collect_null_rows(ds, rows, null_config)
    conditions = sorted({r["category"] for r in rows})
    save_json(
        manifest_path,
        dict(
            rows=rows,
            null_rows=null_rows,
            conditions=conditions,
            missing=missing,
            config_sha256=digest,
            source_hashes={
                k: sha(ds[k]) for k in ("train_list", "anchors", "covariance", "null_plan")
            },
        ),
    )
    print(
        dataset,
        "manifest",
        len(rows),
        "missing",
        missing,
        "conditions",
        len(conditions),
        flush=True,
    )


def extract_null(config, digest):
    """Encode each dataset's shared null-window frames once, resuming from cached parts."""
    from decord import VideoReader, cpu
    from PIL import Image

    encoder = None
    for dataset in config["datasets"]:
        directory = Path(config["output"]) / dataset
        manifest = json.loads((directory / "manifest.json").read_text())
        output = directory / "normal_null.npz"
        if _null_output_is_current(output, digest):
            continue
        if encoder is None:
            encoder = QwenEncoder()
        features = _encode_null_rows(
            directory, dataset, manifest, digest, encoder, VideoReader, cpu, Image
        )
        save_npz(
            output,
            hidden_features=np.stack(features),
            categories=manifest["conditions"],
            video_names=[r["id"] for r in manifest["null_rows"]],
            segment_indices=[r["segment"] for r in manifest["null_rows"]],
            model_id=MODEL_ID,
            model_revision=MODEL_REVISION,
            contains_test_annotations=False,
            config_sha256=digest,
        )


def _null_output_is_current(output, digest):
    """True if a validated normal_null.npz already exists for this config."""
    if not output.exists():
        return False
    with np.load(output) as d:
        if str(d["config_sha256"]) != digest:
            raise ValueError("Null config mismatch")
    return True


def _encode_null_rows(directory, dataset, manifest, digest, encoder, VideoReader, cpu, Image):
    """Encode (or load a cached part for) each null window, across all category prompts."""
    features = []
    for i, row in enumerate(manifest["null_rows"]):
        path = directory / "null_parts" / f"{i:03d}.npz"
        if path.exists():
            with np.load(path) as d:
                if str(d["config_sha256"]) != digest:
                    raise ValueError("Null part config mismatch")
                hidden = d["hidden_features"]
        else:
            reader = VideoReader(row["video"], ctx=cpu(0), num_threads=2)
            fps = float(reader.get_avg_fps())
            frames = [
                Image.fromarray(f)
                for f in reader.get_batch(
                    list(range(row["segment"] * 16, (row["segment"] + 1) * 16))
                ).asnumpy()
            ]
            hidden = np.stack(
                [
                    encoder.encode(
                        video_prompt(dataset, category_arg(c, dataset), fps), frames, fps
                    )
                    for c in manifest["conditions"]
                ]
            )
            save_npz(
                path,
                hidden_features=hidden,
                config_sha256=digest,
                video_name=row["id"],
                segment_index=row["segment"],
            )
        if hidden.shape != (len(manifest["conditions"]), 2560) or not np.isfinite(hidden).all():
            raise ValueError("Invalid null hidden")
        features.append(hidden)
        print(dataset, "null", i + 1, "/", len(manifest["null_rows"]), flush=True)
    return features


def build_spaces(dataset, ds, regularization):
    with np.load(ds["anchors"]) as a, np.load(ds["covariance"]) as c:
        spaces = build_unified_spaces(
            a["hidden_features"],
            a["categories"],
            ANOMALY_ORDER if dataset == "ucf" else XD_ANOMALY_ORDER,
            c["hidden_features"],
            regularization,
        )
    return spaces


def load_null_locations(directory, digest, spaces, ds):
    with np.load(directory / "normal_null.npz") as d:
        if str(d["config_sha256"]) != digest:
            raise ValueError("Null protocol mismatch")
        null_hidden = d["hidden_features"]
        null_categories = d["categories"].astype(str)
    null_locations = {}
    for i, category in enumerate(null_categories):
        raw, white = score_hidden_endpoints(null_hidden[:, i], spaces, ds["tau"])
        null_locations[category] = float(np.median(raw + ds["alpha"] * (white - raw)))
    return null_hidden, null_locations


def load_or_score_native(directory, row, digest, dataset, ds, spaces, null_locations):
    path = directory / "native_scores" / (row["id"] + ".npz")
    if path.exists():
        with np.load(path) as d:
            if str(d["config_sha256"]) != digest or str(d["hidden_sha256"]) != row["sha256"]:
                raise ValueError("Native score provenance mismatch")
            values = d["scores"]
    else:
        if sha(row["hidden"]) != row["sha256"]:
            raise ValueError("Hidden changed after manifest creation")
        hidden = load_training_hidden(
            row["hidden"],
            dict(id=row["id"], category=category_arg(row["category"], dataset)),
            dataset,
        )
        raw, white = score_hidden_endpoints(hidden, spaces, ds["tau"])
        values = (
            raw + ds["alpha"] * (white - raw) - ds["beta"] * null_locations[row["category"]]
        ).astype(np.float32)
        save_npz(
            path,
            scores=values,
            raw_scores=raw.astype(np.float32),
            whitened_scores=white.astype(np.float32),
            video_name=row["id"],
            category=row["category"],
            hidden_sha256=row["sha256"],
            config_sha256=digest,
            contains_test_annotations=False,
        )
    return values


def score_dataset(config, digest, dataset, ds):
    """Score every manifest row, publish routing/dense caches, and refresh data.yaml."""
    directory = Path(config["output"]) / dataset
    manifest = json.loads((directory / "manifest.json").read_text())
    spaces = build_spaces(dataset, ds, config["regularization"])
    null_hidden, null_locations = load_null_locations(directory, digest, spaces, ds)
    pooled, names, labels, available = _score_manifest_rows(
        directory, manifest, digest, dataset, ds, spaces, null_locations
    )
    scores = np.stack(pooled)
    names, labels, available = np.array(names), np.array(labels), np.array(available)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite cache")
    metadata = dict(
        contains_test_annotations=False,
        tau=ds["tau"],
        alpha=ds["alpha"],
        beta=ds["beta"],
        pooling="score",
        dataset=dataset,
        target_length=ds["target_length"],
        config_sha256=digest,
        normal_null_sha256=sha(directory / "normal_null.npz"),
    )
    _publish_score_caches(directory, names, scores, labels, available, metadata, ds)
    summary = dict(
        dataset=dataset,
        videos=len(names),
        available=int(available.sum()),
        missing=names[~available].tolist(),
        anomaly_videos=int(labels.sum()),
        native_segments=sum(r.get("segments", 0) for r in manifest["rows"]),
        null_shape=list(null_hidden.shape),
        null_locations=null_locations,
        spaces_diagnostics=dict(spaces.diagnostics),
        parameters=metadata,
        finite=True,
        generated_metrics=None,
    )
    if not (directory / "summary.json").exists():
        save_json(directory / "summary.json", summary)
    _refresh_dataset_yaml(ds, directory)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


def _score_manifest_rows(directory, manifest, digest, dataset, ds, spaces, null_locations):
    """Native-score each manifest row (or zero-fill if its hidden cache is missing)."""
    pooled, names, labels, available = [], [], [], []
    for i, row in enumerate(manifest["rows"]):
        names.append(row["id"])
        labels.append(row["label"])
        available.append(row["available"])
        if not row["available"]:
            pooled.append(np.zeros(ds["target_length"], np.float32))
            continue
        values = load_or_score_native(directory, row, digest, dataset, ds, spaces, null_locations)
        pooled.append(process_feat(values[:, None], ds["target_length"])[:, 0])
        if (i + 1) % 100 == 0:
            print(dataset, "score", i + 1, "/", len(manifest["rows"]), flush=True)
    return pooled, names, labels, available


def _publish_score_caches(directory, names, scores, labels, available, metadata, ds):
    """Write (once) and round-trip-verify the routing and dense PRISM score caches."""
    for filename, mask, role in [
        ("prism_routing.npz", labels == 1, "training_only_routing"),
        ("prism_dense.npz", np.ones(len(names), bool), "training_only_prism_before_lap_fusion"),
    ]:
        path = directory / filename
        if not path.exists():
            save_npz(
                path,
                video_names=names[mask],
                scores=scores[mask],
                labels=labels[mask],
                reference_available=available[mask],
                role=role,
                **metadata,
            )
        loaded = ScoreCache(path, ds["target_length"])
        np.testing.assert_array_equal(loaded.scores, scores[mask])
        np.testing.assert_array_equal(loaded.available, available[mask])


def _refresh_dataset_yaml(ds, directory):
    """Point data.yaml's PRISM/teacher cache fields at this run's fused-input scope."""
    data_path = Path(ds["data_config"])
    data = yaml.safe_load(data_path.read_text())
    data = {
        k: str((data_path.parent / v).resolve()) if isinstance(v, str) and v else v
        for k, v in data.items()
    }
    data["prism_first_cache"] = str(directory / "prism_routing.npz")
    # No old fused targets: this placeholder deliberately requires a new seed-matched export.
    data["distill_teacher_cache"] = str(directory / "teacher_seed42.npz")
    target = directory / "data.yaml"
    if not target.exists():
        with target.open("x") as handle:
            yaml.safe_dump(data, handle, sort_keys=False)


def main():
    parser = argparse.ArgumentParser(description="Build prompt-matched PRISM routing/dense caches from a shared YAML recipe.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage", choices=["prepare", "null", "score", "all"], default="all")
    args = parser.parse_args()
    config, digest = read_recipe(args.config), sha(args.config)
    if args.stage in ("prepare", "all"):
        prepare(config, digest)
    if args.stage in ("null", "all"):
        extract_null(config, digest)
    if args.stage in ("score", "all"):
        summaries = [
            score_dataset(config, digest, dataset, ds) for dataset, ds in config["datasets"].items()
        ]
        path = Path(config["output"]) / "summary.json"
        if not path.exists():
            save_json(
                path,
                dict(
                    config_sha256=digest,
                    datasets=summaries,
                    scope="PRISM routing and dense inputs; LAP fusion is subsequent",
                ),
            )


if __name__ == "__main__":
    main()
