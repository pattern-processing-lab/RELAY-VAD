import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .outputs import ScoringOutput, TrainForwardOutput
from .selection import (
    gather_crop_features,
    apply_mil_selector_dropout,
    calculate_abn,
    calculate_triplet,
)
from .temporal import Aggregate
from .prism_first_candidates import select_candidates


def weight_init(m):
    classname = m.__class__.__name__
    if (
        (classname.find("Conv") != -1 or classname.find("Linear") != -1)
        and hasattr(m, "weight")
        and (m.weight is not None)
    ):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0)


class Model(nn.Module):
    def __init__(self, args):
        """Build the shared encoder and temporal pyramid."""
        super().__init__()
        self._build_base_encoder(args)
        self._build_pyramid_heads(args)

    def _build_base_encoder(self, args):
        """LAP visual/caption aggregation and the shared MIL classifier head."""
        self.batch_size = args.batch_size
        self.topk = max(1, args.clip_dim // 10)
        abnormal_bank = (
            np.load(args.text_bank_path)
            if args.text_bank_path
            else np.empty((0, args.emb_dim), np.float32)
        )
        self.register_buffer("abn_bank", torch.from_numpy(abnormal_bank), persistent=False)
        self.threshold = args.prism_first_high_threshold
        self.Aggregate = Aggregate(args.feature_size)
        self.vis_ln = nn.LayerNorm(args.feature_size)
        self.text_ln = nn.LayerNorm(args.emb_dim)
        self.fc1 = nn.Linear(args.feature_size + args.emb_dim, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 1)
        self.drop_out = nn.Dropout(args.dropout)
        self.relu = nn.ReLU()
        self.triplet = nn.TripletMarginLoss(margin=1, reduction="mean")
        self.gama = args.gama
        self.apply(weight_init)

    def _build_pyramid_heads(self, args):
        self.pyramid_scales = [int(s) for s in args.pyramid_scales.split(",")]
        self.pyramid_heads = nn.ModuleList([nn.Linear(512, 1) for _ in self.pyramid_scales])
        for head in self.pyramid_heads:
            nn.init.kaiming_normal_(head.weight, nonlinearity="linear")
            nn.init.constant_(head.bias, 0.0)
        self.pyramid_weights = nn.ParameterList(
            [nn.Parameter(torch.tensor(0.0)) for _ in self.pyramid_scales]
        )

    def _encode_features(self, inputs, text):
        """Aggregate each modality, align caption length, then concatenate features."""
        visual_features = inputs
        batch_size, crop_count, length, visual_dim = visual_features.size()
        visual_features = visual_features.view(-1, length, visual_dim)
        visual_features = self.vis_ln(visual_features)
        visual_features = self.Aggregate(visual_features)
        visual_features = self.drop_out(visual_features)
        _, _, text_length, text_dim = text.size()
        text_features = text.view(-1, text_length, text_dim)
        text_features = self.text_ln(text_features)
        text_features = self.Aggregate(text_features)
        text_features = self.drop_out(text_features)
        missing = visual_features.shape[1] - text_features.shape[1]
        if missing < 0:
            text_features = text_features[:, :missing, :]
        elif missing > 0:
            # Preserve the historical single tail append for short captions.
            text_features = torch.cat((text_features, text_features[:, -missing:, :]), dim=1)
        length = visual_features.shape[1]
        visual_features = torch.cat([visual_features, text_features], dim=2)
        return visual_features, batch_size, crop_count, length

    def _score(self, inputs, text):
        """Run the shared inference path and expose only tensors needed by training."""
        features, batch_size, crop_count, length = self._encode_features(inputs, text)
        fc1_out = self.relu(self.fc1(features))
        features_avg = fc1_out.view(batch_size, crop_count, length, 512).mean(dim=1)
        hidden = self.drop_out(fc1_out)
        hidden = self.relu(self.fc2(hidden))
        hidden = self.drop_out(hidden)
        logits = self.fc3(hidden)
        scores = self._pyramid_scores(logits, features_avg, batch_size, crop_count, length)
        return ScoringOutput(features, scores)

    def _pyramid_scores(self, fc3_out, fc1_avg, batch_size, crop_count, length):
        """Combine crop logits with gated temporal scales in their original order."""
        main_logits = fc3_out.view(batch_size, crop_count, length, 1).mean(dim=1).squeeze(-1)
        # Add each gated scale in order; regrouping the sum changes rounding.
        fc1_avg_t = fc1_avg.transpose(1, 2)
        for scale, head, gate in zip(self.pyramid_scales, self.pyramid_heads, self.pyramid_weights):
            eff_kernel = min(int(scale), int(length))
            if eff_kernel <= 1:
                continue
            feat_pool = F.avg_pool1d(
                fc1_avg_t, kernel_size=eff_kernel, stride=eff_kernel
            ).transpose(1, 2)
            logit_pool = head(feat_pool).squeeze(-1)
            T_in = logit_pool.shape[-1]
            pos = (torch.arange(length, device=logit_pool.device).float() + 0.5) * (
                T_in / length
            ) - 0.5
            pos = pos.clamp(min=0, max=T_in - 1)
            lo = pos.floor().long()
            hi = (lo + 1).clamp(max=T_in - 1)
            w = (pos - lo.float()).unsqueeze(0)
            logit_up = (1 - w) * logit_pool[:, lo] + w * logit_pool[:, hi]
            residual = gate * logit_up
            main_logits = main_logits + residual
        return torch.sigmoid(main_logits).unsqueeze(-1)

    def forward(self, inputs, text, prism_first_scores=None):
        if prism_first_scores is None:
            return self._score(inputs, text).scores

        # Paired batches contain normal videos first, then abnormal videos.
        b = self.batch_size
        assignment = calculate_abn(self.abn_bank, text[b:, 4])
        features, scores = self._score(inputs, text)
        batch, crops, length = inputs.shape[:3]
        normal_features = features[: b * crops]
        # Separate MIL and LAT views preserve gradient accumulation order.
        normal_scores = scores[:b]
        normal_mil = scores[:b]
        abnormal_features = features[b * crops :]
        abnormal_scores = scores[b:]
        abnormal_mil = scores[b:]
        lat = F.binary_cross_entropy(1 - abnormal_scores, assignment)

        magnitudes = features.norm(p=2, dim=2).view(batch, crops, length).mean(1)
        abnormal_key = apply_mil_selector_dropout(magnitudes[b:], self.drop_out)
        idx, valid = select_candidates(abnormal_key, prism_first_scores, self.topk, self.threshold)
        abnormal = abnormal_features.view(b, crops, length, -1).permute(1, 0, 2, 3)
        selected_abnormal = gather_crop_features(abnormal, idx, valid)
        selected = abnormal_mil.gather(1, idx.unsqueeze(-1))
        score_abnormal = (selected * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)

        normal_key = apply_mil_selector_dropout(magnitudes[:b], self.drop_out)
        idx_normal = normal_key.topk(self.topk, dim=1).indices
        normal = normal_features.view(b, crops, length, -1).permute(1, 0, 2, 3)
        triplet = calculate_triplet(
            normal, normal_scores, abnormal, abnormal_scores, len(self.abn_bank), assignment
        )
        triplet_loss = self.gama * self.triplet(*triplet)
        selected_normal = gather_crop_features(normal, idx_normal)
        score_normal = normal_mil.gather(1, idx_normal.unsqueeze(-1)).mean(1)
        return TrainForwardOutput(
            score_abnormal=score_abnormal,
            score_normal=score_normal,
            features_abnormal=selected_abnormal,
            features_normal=selected_normal,
            scores=scores,
            abn_smooth_loss=lat,
            triplet_loss=triplet_loss,
            idx_abn_valid_mask=valid,
        )
