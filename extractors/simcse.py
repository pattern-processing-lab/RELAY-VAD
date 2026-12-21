import argparse
import json
from pathlib import Path

import numpy as np
import torch

MODEL = "princeton-nlp/sup-simcse-bert-large-uncased"


class SimCSEExtractor:
    def __init__(self, model=MODEL, device="cuda"):
        from transformers import AutoTokenizer, AutoModel

        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, texts, batch_size=64):
        chunks = []
        for start in range(0, len(texts), batch_size):
            tokens = self.tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=32,
                return_tensors="pt",
            ).to(self.device)
            chunks.append(
                self.model(**tokens, return_dict=True).pooler_output.float().cpu().numpy()
            )
        return np.concatenate(chunks).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Supervised SimCSE-BERT-Large: raw pooler_output, max length 32, FP32.")
    parser.add_argument("--captions", help="JSONL: {id, captions: [...]} or {video: [...]}")
    parser.add_argument("--bank", help="JSON array of strings")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    encoder = SimCSEExtractor(args.model, args.device)
    if args.bank:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, encoder.encode(json.loads(Path(args.bank).read_text())))
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        for line in Path(args.captions).read_text().splitlines():
            row = json.loads(line)
            if "captions" in row:
                name, captions = row["id"], row["captions"]
            else:
                name, captions = next(iter(row.items()))
                name = Path(name).stem
            captions = [str(s).strip() for s in captions if str(s).strip()]
            np.save(args.output / (name + "_emb.npy"), encoder.encode(captions))


if __name__ == "__main__":
    main()
