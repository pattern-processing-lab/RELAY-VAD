import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .prism import MODEL_REVISION, QwenEncoder, video_prompt
from .prism_prompts import CATEGORY_OBSERVABLES, XD_CATEGORY_OBSERVABLES


def sample_segments(name, count, clips, seed):
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return np.sort(rng.choice(count, size=min(clips, count), replace=False))


def parse_args():
    parser = argparse.ArgumentParser(description="Build a UCF/XD category-conditioned normal-training calibration bank.")
    parser.add_argument("--dataset", choices=["ucf", "xd"], default="ucf")
    parser.add_argument(
        "--videos", required=True, help="All normal-training videos, JSONL id/video"
    )
    parser.add_argument(
        "--count", type=int, required=True, help="Use the archived calibration count"
    )
    parser.add_argument("--clips", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.count <= 0 or args.clips <= 0:
        parser.error("--count and --clips must be positive")
    return args


def extract_bank(args):
    from decord import VideoReader, cpu
    from PIL import Image

    rows = sorted(
        [json.loads(l) for l in Path(args.videos).read_text().splitlines()], key=lambda r: r["id"]
    )
    chosen = np.sort(np.random.default_rng(args.seed).choice(len(rows), args.count, replace=False))
    encoder = QwenEncoder(args.model, args.device)
    categories = tuple(CATEGORY_OBSERVABLES if args.dataset == "ucf" else XD_CATEGORY_OBSERVABLES)
    features, names, segments = [], [], []
    for index in chosen:
        row = rows[index]
        reader = VideoReader(row["video"], ctx=cpu(0), num_threads=2)
        fps = float(reader.get_avg_fps())
        for segment in sample_segments(row["id"], len(reader) // 16, args.clips, args.seed):
            frames = [
                Image.fromarray(f)
                for f in reader.get_batch(
                    list(range(int(segment) * 16, (int(segment) + 1) * 16))
                ).asnumpy()
            ]
            features.append(
                np.stack(
                    [
                        encoder.encode(video_prompt(args.dataset, c, fps), frames, fps)
                        for c in categories
                    ]
                )
            )
            names.append(row["id"])
            segments.append(segment)
    return features, categories, names, segments


def save_bank(args, features, categories, names, segments):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        hidden_features=np.stack(features),
        categories=categories,
        video_names=names,
        segment_indices=segments,
        seed=args.seed,
        dataset=args.dataset,
        model=args.model,
        model_revision=MODEL_REVISION,
        count=args.count,
        clips=args.clips,
        contains_test_annotations=False,
    )


def main():
    args = parse_args()
    features, categories, names, segments = extract_bank(args)
    save_bank(args, features, categories, names, segments)


if __name__ == "__main__":
    main()
