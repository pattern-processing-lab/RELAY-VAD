import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def crop_views(frame, size=336):
    height, width = round(256 / 224 * size), round(340 / 224 * size)
    frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
    h, w = height - size, width - size
    positions = [(h // 2, w // 2), (0, 0), (0, w), (h, 0), (h, w)]
    crops = [np.ascontiguousarray(frame[y : y + size, x : x + size]) for y, x in positions]
    return crops + [np.ascontiguousarray(crop[:, ::-1]) for crop in crops]


class PEExtractor:
    def __init__(self, checkpoint=None, device="cuda"):
        from core.vision_encoder import pe, transforms

        options = {"checkpoint_path": checkpoint} if checkpoint else {}
        self.model = (
            pe.CLIP.from_config("PE-Core-L14-336", pretrained=True, **options).to(device).eval()
        )
        self.transform = transforms.get_image_transform(self.model.image_size)
        self.device = device

    @torch.inference_mode()
    def video(self, path, batch_size=16, *, pad_final=False, progress=None):
        """Encode offset 8 per 16-frame block, optionally padding the tail with its last frame."""
        reader = cv2.VideoCapture(str(path))
        frames, output, frame_index = [], [[] for _ in range(10)], 0
        center = None
        completed = 0

        def encode(frames):
            nonlocal completed
            views = [crop_views(frame, self.model.image_size) for frame in frames]
            for crop in range(10):
                batch = torch.stack([self.transform(Image.fromarray(v[crop])) for v in views]).to(
                    self.device
                )
                with torch.autocast(
                    "cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")
                ):
                    features = self.model.encode_image(batch, normalize=False)
                output[crop].append(features.float().cpu().numpy())
            completed += len(frames)
            if progress is not None:
                progress(completed)

        try:
            while True:
                ok, frame = reader.read()
                if not ok:
                    break
                offset = frame_index % 16
                if offset == 8 or (pad_final and offset < 8):
                    center = frame
                if offset == 15:
                    frames.append(cv2.cvtColor(center, cv2.COLOR_BGR2RGB))
                    if len(frames) == batch_size:
                        encode(frames)
                        frames = []
                frame_index += 1
            if pad_final and frame_index % 16:
                frames.append(cv2.cvtColor(center, cv2.COLOR_BGR2RGB))
        finally:
            reader.release()
        if frames:
            encode(frames)
        if not output[0]:
            raise ValueError("動画から特徴抽出に必要なフレームを読み込めませんでした。")
        return np.stack([np.concatenate(crop) for crop in output]).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="PE-Core-L14-336 final: raw visual features.")
    parser.add_argument("--videos", required=True, help="JSONL rows: id, video")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    encoder = PEExtractor(args.checkpoint, args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for line in Path(args.videos).read_text().splitlines():
        row = json.loads(line)
        np.save(args.output / (row["id"] + ".npy"), encoder.video(row["video"]))


if __name__ == "__main__":
    main()
