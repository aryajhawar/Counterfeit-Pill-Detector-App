"""Dense local imprint reranking on the ResNet/OCR shortlist."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pill_recognition.models.align_v10 import CHANNELS, SIDE, STATS
from pill_recognition.models.pill_matcher_v7 import assignments


class StrokeMatcher(nn.Module):
    """Share a CNN across all candidates, both faces and both possible alignments."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(STATS))
        self.register_buffer("std", torch.ones(STATS))
        self.spatial = nn.Sequential(
            nn.Conv2d(CHANNELS, 16, 1), nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(24, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU())
        self.side = nn.Sequential(nn.Linear(48+STATS, 32), nn.SiLU(), nn.Dropout(.15),
                                  nn.Linear(32, 1))

    @torch.no_grad()
    def calibrate(self, train):
        stats = train[..., :STATS].reshape(-1, STATS)
        self.mean.copy_(stats.mean(0))
        self.std.copy_(stats.std(0).clamp_min(.005))

    def forward(self, evidence):
        stats = ((evidence[..., :STATS] - self.mean)/self.std).clamp(-5, 5)
        maps = evidence[..., STATS:].reshape(-1, CHANNELS, SIDE, SIDE)
        if self.training:
            maps = maps.rot90(int(torch.randint(4, ())), (-2, -1))
            if torch.rand(()) < .5:
                maps = maps.flip(-1)
        x = self.spatial(torch.log1p(maps.clamp_min(0)))
        pooled = torch.cat([x.mean((2, 3)), x.amax((2, 3)), stats.reshape(-1, STATS)], dim=1)
        return self.side(pooled).reshape(evidence.shape[:-1]).mean(-1)


def objective(logits, visual):
    """Rank one true product over four mined negatives plus supervision on each face."""
    # V5 is stronger on the training products. Vary its influence during training.
    joint = logits + torch.rand_like(visual[:, :1, :1, :1])*10*visual
    pairs = assignments(joint).amax(-1)
    labels = torch.zeros(len(pairs), dtype=torch.long, device=pairs.device)
    sides = logits.diagonal(dim1=-2, dim2=-1).transpose(1, 2).flatten(0, 1)
    return F.cross_entropy(pairs, labels) + .4*F.cross_entropy(sides, labels.repeat_interleave(2))


def prior_scores(scores, margin):
    """Apply the previous verifier's signed gap to the top two, preserving lower ranks."""
    result = scores.copy()
    result[:, 1] = result[:, 0] - np.abs(margin)
    result[:, 2:] -= np.maximum(scores[:, 1] - result[:, 1], 0)[:, None]
    reverse = margin < 0
    result[reverse, :2] = result[reverse, 1::-1]
    return result


def rerank(head, scores):
    """The shortlist is label-free and all positions after the scored prefix are stable."""
    if scores.ndim != 2 or len(scores) != len(head) or not 2 <= scores.shape[1] <= head.shape[1]:
        raise ValueError("Expected a scored prefix for every query")
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite V10 scores")
    result = head.copy()
    order = np.argsort(-scores, axis=1, kind="stable")
    result[:, :order.shape[1]] = np.take_along_axis(head, order, axis=1)
    return result
