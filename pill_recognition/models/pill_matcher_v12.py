"""Score registered intensity, ink and color evidence from the two pill faces."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pill_recognition.models.pill_matcher_v7 import assignments
from pill_recognition.models.registration_v12 import PLANES, PATCH, STATS


class PrintMatcher(nn.Module):
    """One shared verifier for both sides and all candidates, with a color branch."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(STATS))
        self.register_buffer("scale", torch.ones(STATS))
        self.conv = nn.Sequential(
            nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(24, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU())
        self.print_head = nn.Sequential(nn.Linear(60, 32), nn.SiLU(), nn.Dropout(.1), nn.Linear(32, 1))
        self.color_head = nn.Sequential(nn.Linear(4, 12), nn.SiLU(), nn.Linear(12, 1))

    @torch.no_grad()
    def calibrate(self, training):
        stats = training[..., :STATS].reshape(-1, STATS).float()
        self.center.copy_(stats.mean(0))
        self.scale.copy_(stats.std(0).clamp_min(.01))

    def forward(self, features):
        stats = ((features[..., :STATS].float() - self.center) / self.scale).clamp(-5, 5)
        maps = features[..., STATS:].reshape(-1, PLANES, PATCH, PATCH).float()
        if self.training:
            maps = maps.rot90(int(torch.randint(4, ())), (-1, -2))
            if torch.rand(()) < .5:
                maps = maps.flip(-1)
        a, b = maps[:, ::2], maps[:, 1::2]
        x = self.conv(torch.cat([a, b, a*b, (a-b).abs()], dim=1))
        pooled = torch.cat([x.mean((2, 3)), x.amax((2, 3)), stats[..., :12].reshape(-1, 12)], 1)
        return self.print_head(pooled).reshape(features.shape[:-1]), self.color_head(stats[..., 12:]).squeeze(-1)


def paired(logits):
    return assignments(logits).amax(-1)


def loss(printed, color):
    """Pair ranking plus individual side supervision and a hardest-impostor term."""
    truth = torch.zeros(len(printed), device=printed.device, dtype=torch.long)
    joint = paired(printed + color)
    hard = F.softplus(joint[:, 1:].amax(1) - joint[:, 0])
    sides = printed.diagonal(dim1=-2, dim2=-1).transpose(1, 2).flatten(0, 1)
    return (F.cross_entropy(joint, truth) + .5 * hard.mean()
            + .4 * F.cross_entropy(sides, truth.repeat_interleave(2))
            + .25 * F.cross_entropy(paired(color), truth))


def extend(scores, width):
    """Keep the V11 order. Assign decreasing scores to the previously unscored tail."""
    if width < scores.shape[1]:
        raise ValueError("Cannot drop V11 candidates")
    tail = scores.min(1, keepdims=True) - .04 * np.arange(1, width-scores.shape[1]+1, dtype=scores.dtype)
    return np.column_stack([scores, tail])
