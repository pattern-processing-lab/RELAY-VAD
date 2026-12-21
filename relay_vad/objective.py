import torch
import torch.nn.functional as F

from .losses.core import mil_loss
from .losses.ipat import compute_ipat_loss


class TrainingObjective:
    def __init__(self, args, device, prism_cache, teacher_cache=None):
        self.args = args
        self.device = device
        self.prism_cache = prism_cache
        self.teacher_cache = teacher_cache

    def __call__(self, model, normal, abnormal):
        args = self.args
        model.train()
        visual = torch.cat((normal[0], abnormal[0])).to(self.device)
        text = torch.cat((normal[1], abnormal[1])).to(self.device)
        prism = self.prism_cache.batch(
            abnormal[3], self.device, unavailable_value=args.prism_first_high_threshold - 1
        )
        out = model(visual, text, prism_first_scores=prism)
        scores = out.scores.squeeze(-1)
        terms = {}
        if self.teacher_cache is not None:
            names = list(normal[3]) + list(abnormal[3])
            target = self.teacher_cache.batch(names, self.device)
            terms["distill"] = F.binary_cross_entropy(
                scores.float().clamp(1e-5, 1 - 1e-5), target.detach()
            )
        anomaly = scores.flatten()[args.batch_size * args.clip_dim :]
        sparse = 8e-3 * torch.norm(anomaly, dim=0).mean()
        grid = anomaly.reshape(-1, args.clip_dim)
        smooth = args.smooth_lambda * ((grid[:, 1:] - grid[:, :-1]) ** 2).sum()
        mil = mil_loss(out, normal[2], abnormal[2], args)
        total = mil + smooth + sparse
        terms.update(mil=mil, smooth=smooth, sparse=sparse)
        if self.teacher_cache is not None:
            total = total + args.distill_lambda_score * terms["distill"]
        total = total + (args.beta * out.abn_smooth_loss + out.triplet_loss)
        ipat = compute_ipat_loss(scores, args.ipat_kappa, args.ipat_temp)
        terms.update(lat=out.abn_smooth_loss, triplet=out.triplet_loss, ipat_kl=ipat)
        return total + args.ipat_lambda_kl * ipat, terms
