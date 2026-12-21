import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import VideoDataset, evaluation_to_device, process_feat
from .evaluate import load_model, configure_evaluation
from .postprocess import extract_segment_scores


class TeacherExportDataset(VideoDataset):
    """Align captions to native visual T first, then pool both branches.

    This is the archived fixed-grid Teacher export contract. Training itself
    pools visual and caption sequences independently.
    """

    def __init__(self, list_path, visual_prefix, text_prefix, segments, dataset):
        super().__init__(
            list_path,
            visual_prefix,
            text_prefix,
            segments,
            dataset,
            training=False,
        )

    def __getitem__(self, index):
        visual, text, name = super().__getitem__(index)
        visual = np.stack([process_feat(c, self.segments) for c in visual])
        text = np.stack([process_feat(c, self.segments) for c in text])
        return visual, text, name


def export_teacher(args, checkpoint, destination, device):
    configure_evaluation(args.seed)
    model = load_model(args, checkpoint, device)
    dataset = TeacherExportDataset(
        args.train_list,
        args.visual_prefix,
        args.text_prefix,
        args.clip_dim,
        args.dataset,
    )
    loader = DataLoader(dataset, batch_size=1, num_workers=args.workers)
    names, scores, labels = [], [], []
    with torch.inference_mode():
        for index, (visual, text, ids) in enumerate(loader):
            visual = evaluation_to_device(visual, device)
            text = evaluation_to_device(text, device)
            output = model(visual, text)
            scores.append(extract_segment_scores(output).cpu().numpy())
            names.append(ids[0])
            labels.append(dataset.rows[index]["label"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as handle:
        np.savez(
            handle,
            video_names=np.asarray(names),
            scores=np.stack(scores),
            labels=np.asarray(labels),
            target_length=args.clip_dim,
            contains_test_annotations=False,
            role="training_only_lap",
        )
