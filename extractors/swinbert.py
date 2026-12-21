import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image


class SwinBERTExtractor:
    def __init__(self, source, checkpoint, training_config, bert, device="cuda"):
        sys.path.insert(0, str(Path(source).resolve()))
        from src.modeling.video_swin.swin_transformer import SwinTransformer3D
        from src.modeling.video_swin.config import Config
        from src.modeling.load_bert import get_bert_model
        from src.modeling.video_captioning_e2e_vid_swin_bert import VideoTransformer
        from src.datasets.caption_tensorizer import build_tensorizer
        from src.datasets.data_utils.video_transforms import Compose, Resize, CenterCrop, Normalize
        from src.datasets.data_utils.volume_transforms import ClipToTensor

        args = SimpleNamespace(**json.loads(Path(training_config).read_text()))
        args.model_name_or_path = str(bert)
        args.config_name = args.tokenizer_name = ""
        args.use_checkpoint = False
        args.device = device
        args.max_img_seq_length = int(args.max_num_frames / 2) * (args.img_res // 32) ** 2
        stem = f"swin_{args.vidswin_size}_patch244_window877_kinetics{args.kinetics}_22k.py"
        if args.img_res == 384:
            stem = (
                f"swin_{args.vidswin_size}_384_patch244_window81212_kinetics{args.kinetics}_22k.py"
            )
        config_path = Path(source) / "src/modeling/video_swin" / stem
        backbone_config = Config.fromfile(str(config_path)).model["backbone"]
        architecture = {
            k: backbone_config[k]
            for k in ["patch_size", "embed_dim", "depths", "num_heads", "window_size", "patch_norm"]
        }
        backbone = SwinTransformer3D(
            **architecture,
            pretrained=None,
            pretrained2d=False,
            drop_path_rate=0.2,
            use_checkpoint=False,
        )

        class VideoSwin(torch.nn.Module):
            def __init__(self, backbone):
                super().__init__()
                self.backbone = backbone

            def forward(self, images):
                return self.backbone(images)

        bert_model, config, self.tokenizer = get_bert_model(args)
        self.model = VideoTransformer(args, config, VideoSwin(backbone), bert_model)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(
            state if isinstance(state, dict) else state.state_dict(), strict=True
        )
        self.model = self.model.float().to(device).eval()
        self.tensorizer = build_tensorizer(args, self.tokenizer, is_train=False)
        self.transform = Compose(
            [
                Resize(args.img_res),
                CenterCrop((args.img_res, args.img_res)),
                ClipToTensor(channel_nb=3),
                Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.args = args

    @torch.inference_mode()
    def caption(self, frames):
        args, tokenizer = self.args, self.tokenizer
        frames = self.transform([Image.fromarray(frame) for frame in frames]).permute(1, 0, 2, 3)
        sample = self.tensorizer.tensorize_example_e2e("", frames)
        names = ["input_ids", "attention_mask", "token_type_ids", "img_feats", "masked_pos"]
        inputs = {name: value[None].to(args.device) for name, value in zip(names, sample)}
        cls, sep, pad, mask = tokenizer.convert_tokens_to_ids(
            [tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token, tokenizer.mask_token]
        )
        inputs.update(
            is_decode=True,
            do_sample=False,
            bos_token_id=cls,
            pad_token_id=pad,
            eos_token_ids=[sep],
            mask_token_id=mask,
            add_od_labels=args.add_od_labels,
            od_labels_start_posid=args.max_seq_a_length,
            max_length=args.max_gen_length,
        )
        for name in [
            "num_beams",
            "temperature",
            "top_k",
            "top_p",
            "repetition_penalty",
            "length_penalty",
            "num_return_sequences",
            "num_keep_best",
        ]:
            inputs[name] = getattr(args, name)
        output = self.model(**inputs)[0]
        return tokenizer.decode(output[0, 0].tolist(), skip_special_tokens=True)

    def video(self, path):
        import av

        with av.open(str(path)) as container:
            frames = [frame.to_rgb().to_ndarray() for frame in container.decode(video=0)]
        length = self.args.max_num_frames
        captions = []
        for start in range(0, len(frames), 16):
            window = frames[start : start + length]
            window += [window[-1]] * (length - len(window))
            captions.append(self.caption(window))
        return captions


def main():
    parser = argparse.ArgumentParser(description="Dense SwinBERT captions: 64-frame windows every 16 frames, last-frame padding.\n\nThe public Microsoft SwinBERT source provides the pretrained architecture;\nthis module owns loading, preprocessing and extraction without its launcher.\n")
    parser.add_argument("--source", required=True, help="Public microsoft/SwinBERT checkout")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--training-config", required=True, help="Checkpoint log/args.json")
    parser.add_argument("--bert", required=True, help="BERT config/tokenizer directory")
    parser.add_argument("--videos", required=True, help="JSONL: id, video")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    encoder = SwinBERTExtractor(
        args.source, args.checkpoint, args.training_config, args.bert, args.device
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        for line in Path(args.videos).read_text().splitlines():
            row = json.loads(line)
            handle.write(
                json.dumps(dict(id=row["id"], captions=encoder.video(row["video"]))) + "\n"
            )
            handle.flush()


if __name__ == "__main__":
    main()
