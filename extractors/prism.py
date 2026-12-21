import argparse
import json
from pathlib import Path

import numpy as np

from . import prism_prompts as prompts
from .prism_space import build_unified_spaces, score_hidden_endpoints
from relay_vad.dataset import process_feat

MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"


def video_prompt(dataset, category, fps):
    info = dict(frame_indices=list(range(16)), target_input_start=0, target_input_end=16)
    if dataset == "ucf":
        return prompts.ucf_build_video_prompt(category, info, fps)
    categories = category if isinstance(category, list) else [category]
    return prompts.xd_build_video_prompt(categories, info, fps)


def source_indices(segment_count, length):
    """Fixed-grid bin centers; length=0 retains all complete native segments."""
    if length == 0:
        return np.arange(segment_count)
    boundaries = np.linspace(0, segment_count, length + 1).astype(int)
    return np.array(
        [
            (lo + hi - 1) // 2 if hi > lo else min(lo, segment_count - 1)
            for lo, hi in zip(boundaries[:-1], boundaries[1:])
        ]
    )


class QwenEncoder:
    def __init__(self, model=MODEL_ID, device="cuda", attention="sdpa", manual_device=False):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.device = device
        self.processor = AutoProcessor.from_pretrained(
            model, revision=MODEL_REVISION, use_fast=True
        )
        placement = {"low_cpu_mem_usage": False} if manual_device else {"device_map": {"": device}}
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model,
            revision=MODEL_REVISION,
            dtype=torch.bfloat16,
            attn_implementation=attention,
            **placement,
        ).eval()
        if manual_device:
            self.model.to(device)

    def encode(self, prompt, frames=None, fps=None):
        return self.encode_prepared([self.prepare(prompt, frames, fps)])[0]

    def prepare(self, prompt, frames=None, fps=None):
        content = []
        if frames is not None:
            content.append(
                dict(
                    type="video",
                    video=frames,
                    sample_fps=float(fps),
                    resized_height=224,
                    resized_width=224,
                )
            )
        content.append(dict(type="text", text=prompt))
        messages = [dict(role="user", content=content)]
        text = (
            self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            + "OPTION="
        )
        if frames is None:
            inputs = self.processor(text=text, return_tensors="pt")
        else:
            from qwen_vl_utils import process_vision_info

            images, videos, kwargs = process_vision_info(
                messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True
            )
            videos, metadata = zip(*videos)
            assert kwargs["do_sample_frames"] is False
            inputs = self.processor(
                text=text,
                images=images,
                videos=list(videos),
                video_metadata=list(metadata),
                return_tensors="pt",
                do_resize=False,
                **kwargs,
            )
            assert inputs["video_grid_thw"].tolist() == [[8, 14, 14]]
        return inputs

    def encode_prepared(self, prepared):
        """Left-pad independent requests, preserving the final-token readout."""
        import torch

        length = max(p["input_ids"].shape[1] for p in prepared)
        inputs = {}
        for key in prepared[0]:
            values = [p[key] for p in prepared]
            if key in ("input_ids", "attention_mask"):
                pad = self.processor.tokenizer.pad_token_id if key == "input_ids" else 0
                values = [torch.nn.functional.pad(v, (length-v.shape[1], 0), value=pad)
                          for v in values]
            inputs[key] = torch.cat(values, dim=0).to(self.device)
        with torch.inference_mode():
            hidden = self.model.model(
                **inputs, use_cache=False, return_dict=True
            ).last_hidden_state[:, -1].float().cpu().numpy()
        if not np.isfinite(hidden).all():
            raise ValueError("Nonfinite Qwen hidden features")
        return hidden


def extract_bank(encoder, rows, dataset):
    build = prompts.ucf_build_text_prompt if dataset == "ucf" else prompts.xd_build_text_prompt
    hidden = [encoder.encode(build(row["description"])) for row in rows]
    return dict(
        hidden_features=np.stack(hidden), categories=np.array([r["category"] for r in rows])
    )


def extract_video(encoder, row, dataset, length):
    from decord import VideoReader, cpu
    from PIL import Image

    reader = VideoReader(row["video"], ctx=cpu(0), num_threads=2)
    fps = float(reader.get_avg_fps())
    indices = np.asarray(row.get("segment_indices", source_indices(len(reader) // 16, length)))
    # Encode repeated fixed-grid centers only once, then restore their exact order.
    encoded = {}
    for index in np.unique(indices):
        frames = [
            Image.fromarray(frame)
            for frame in reader.get_batch(
                list(range(int(index) * 16, (int(index) + 1) * 16))
            ).asnumpy()
        ]
        encoded[index] = encoder.encode(
            video_prompt(dataset, row["category"], fps), frames, fps
        )
    return dict(
        hidden_features=np.stack([encoded[i] for i in indices]),
        source_indices=indices,
        video_name=row["id"],
        category="+".join(row["category"]) if isinstance(row["category"], list) else row["category"],
        video_path=str(row["video"]),
        fps=fps,
        prompt=video_prompt(dataset, row["category"], fps),
        model_revision=MODEL_REVISION,
        contains_test_annotations=False,
    )


def score(hidden, category, spaces, null, alpha, beta):
    raw, white = score_hidden_endpoints(hidden, spaces)
    values = raw + alpha * (white - raw)
    if beta:
        nr, nw = score_hidden_endpoints(null[category], spaces)
        values -= beta * float(np.median(nr + alpha * (nw - nr)))
    return values


def load_training_hidden(path, row, dataset):
    """Accept RELAY and audited ICML native NPZs, with explicit training provenance."""
    with np.load(path, allow_pickle=False) as data:

        def scalar(key):
            return data[key].item()

        if "split" in data and scalar("split") != "train":
            raise ValueError(f"Not a training feature: {path}")
        if "contains_test_annotations" in data:
            if bool(scalar("contains_test_annotations")):
                raise ValueError(f"Test annotations in {path}")
        elif "split" not in data:
            raise ValueError(f"Missing training provenance: {path}")
        if "dataset" in data and scalar("dataset") != dataset:
            raise ValueError(f"Dataset mismatch: {path}")
        if scalar("video_name") != row["id"]:
            raise ValueError(f"Video name mismatch: {path}")
        if scalar("model_revision") != MODEL_REVISION:
            raise ValueError(f"Model revision mismatch: {path}")
        if "model_id" in data and scalar("model_id") != MODEL_ID:
            raise ValueError(f"Model mismatch: {path}")
        category = scalar("category")
        try:
            category = json.loads(category)
        except (ValueError, TypeError):
            pass
        expected = row["category"]
        if dataset == "xd":
            category = category if isinstance(category, list) else category.split("+")
            expected = expected if isinstance(expected, list) else expected.split("+")
        if category != expected:
            raise ValueError(f"Category mismatch: {path}")
        expected_prompt = video_prompt(dataset, expected, float(scalar("fps")))
        if "prompt" not in data or scalar("prompt") != expected_prompt:
            raise ValueError(f"Prompt mismatch: {path}")
        hidden = data["hidden_features"]
        if (
            hidden.ndim != 2
            or hidden.shape[0] == 0
            or hidden.shape[1] != 2560
            or hidden.dtype != np.float32
            or not np.isfinite(hidden).all()
        ):
            raise ValueError(f"Invalid hidden features: {path}")
        return hidden


def score_cache(args):
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    if args.target_length < 0:
        raise ValueError("--target-length must be nonnegative")
    alpha, beta = (0.5, 0.4) if args.dataset == "ucf" else (5.25, 0.0)
    alpha = alpha if args.alpha is None else args.alpha
    beta = beta if args.beta is None else args.beta
    pooling = args.pooling or ("hidden" if args.dataset == "ucf" else "score")
    if not np.isfinite([alpha, beta]).all():
        raise ValueError("alpha and beta must be finite")
    if args.dataset == "xd" and beta:
        raise ValueError(
            "XD null correction requires a validated multi-category calibration protocol"
        )
    if beta and not args.normal_null:
        raise ValueError("--normal-null is required when beta is nonzero")
    with np.load(args.anchors) as bank, np.load(args.covariance or args.anchors) as covariance:
        classes = prompts.ANOMALY_ORDER if args.dataset == "ucf" else prompts.XD_ANOMALY_ORDER
        spaces = build_unified_spaces(
            bank["hidden_features"], bank["categories"], classes, covariance["hidden_features"]
        )
    null = {}
    if beta:
        with np.load(args.normal_null) as data:
            null = {str(c): data["hidden_features"][:, i] for i, c in enumerate(data["categories"])}
    names, scores = [], []
    for line in Path(args.videos).read_text().splitlines():
        row = json.loads(line)
        hidden = load_training_hidden(
            Path(args.hidden) / (row["id"] + ".npz"), row, args.dataset
        )
        names.append(row["id"])
        if args.target_length and pooling == "hidden":
            hidden = process_feat(hidden, args.target_length)
        values = score(hidden, row["category"], spaces, null, alpha, beta)
        if args.target_length and pooling == "score":
            values = process_feat(values.astype(np.float32)[:, None], args.target_length)[:, 0]
        scores.append(values)
    if not scores or len(set(names)) != len(names):
        raise ValueError("Video manifest must be nonempty and have unique IDs")
    scores = np.stack(scores).astype(np.float32)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite PRISM scores")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez(
            handle,
            video_names=names,
            scores=scores,
            contains_test_annotations=False,
            alpha=alpha,
            beta=beta,
            target_length=len(scores[0]),
            dataset=args.dataset,
            pooling=pooling if args.target_length else "none",
            model_revision=MODEL_REVISION,
            hidden_source=str(Path(args.hidden).resolve()),
            videos_source=str(Path(args.videos).resolve()),
            anchors_source=str(Path(args.anchors).resolve()),
            covariance_source=str(Path(args.covariance or args.anchors).resolve()),
            normal_null_source=str(Path(args.normal_null).resolve()) if beta else "",
        )


def main():
    parser = argparse.ArgumentParser(description="Extract frozen Qwen hidden features and score them with text-only C3-PRISM.")
    parser.add_argument("command", choices=["bank", "video", "score"])
    parser.add_argument("--dataset", choices=["ucf", "xd"], required=True)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attention", default="sdpa")
    parser.add_argument("--bank", help="JSON semantic descriptions: category, description")
    parser.add_argument(
        "--videos", help="Training JSONL: id, video, category; optional segment_indices"
    )
    parser.add_argument(
        "--length",
        type=int,
        default=0,
        help="Video extraction: 0=native; UCF routing=100 bin centers",
    )
    parser.add_argument(
        "--target-length",
        type=int,
        default=0,
        help="Scoring output length; --pooling selects the order; 0=keep input grid",
    )
    parser.add_argument("--anchors")
    parser.add_argument(
        "--pooling",
        choices=["hidden", "score"],
        help="Scoring order; default retains UCF=hidden, XD=score",
    )
    parser.add_argument("--alpha", type=float, help="Default: UCF=0.5, XD=5.25")
    parser.add_argument("--beta", type=float, help="Default: UCF=0.4, XD=0; XD requires 0")
    parser.add_argument("--covariance", help="UCF balanced20 bank; XD uses anchors")
    parser.add_argument(
        "--normal-null", help="NPZ hidden_features [clips,categories,D], categories"
    )
    parser.add_argument("--hidden", help="Directory produced by video extraction")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        score_cache(args)
        return
    encoder = QwenEncoder(args.model, args.device, args.attention)
    if args.command == "bank":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            args.output,
            **extract_bank(encoder, json.loads(Path(args.bank).read_text()), args.dataset),
        )
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for line in Path(args.videos).read_text().splitlines():
            row = json.loads(line)
            np.savez(
                args.output / (row["id"] + ".npz"),
                **extract_video(encoder, row, args.dataset, args.length),
            )


if __name__ == "__main__":
    main()
