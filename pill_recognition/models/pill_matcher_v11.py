"""Compare local CNN activations and character probability differences on both faces."""
import torch
from torch import nn
from torch.nn import functional as F

from pill_recognition.models.pill_matcher_v7 import assignments


class LookalikeMatcher(nn.Module):
    """Score each candidate against every other one with the same comparator."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(12, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1, bias=False), nn.BatchNorm2d(24), nn.SiLU())
        self.face = nn.Sequential(nn.Linear(60, 32), nn.SiLU(), nn.Dropout(.1), nn.Linear(32, 1))
        self.rival = nn.Sequential(nn.Linear(120, 32), nn.SiLU(), nn.Linear(32, 1, bias=False))

    def forward(self, evidence):
        maps = evidence.flatten(0, 3)
        if self.training:
            maps = maps.rot90(int(torch.randint(4, ())), (-2, -1))
            if torch.rand(()) < .5:
                maps = maps.flip(-1)
        x = self.local(torch.log1p(maps.clamp_min(0)))
        features = torch.cat([x.mean((2, 3)), x.amax((2, 3)), maps.mean((2, 3))], 1)
        features = features.reshape(*evidence.shape[:4], -1)
        faces = self.face(features).squeeze(-1)
        pair = assignments(faces)
        # Average features by face assignment before comparing competing products.
        views = assignments(features.movedim(-1, 2))
        selected = (views * (2 * pair).softmax(-1).unsqueeze(2)).sum(-1)
        a, b = torch.broadcast_tensors(selected.unsqueeze(2), selected.unsqueeze(1))
        relative = self.rival(torch.cat([a-b, a*b], -1)).squeeze(-1)
        margins = relative - relative.transpose(1, 2)
        return pair.amax(-1) + margins.mean(2), faces


def ranking_loss(scores, faces):
    """Only training puts the real ID first. Penalize its strongest rival separately."""
    truth = torch.zeros(len(scores), dtype=torch.long, device=scores.device)
    competitor = scores[:, 1:].amax(1)
    hard = F.softplus(.4 + competitor - scores[:, 0]).mean()
    sides = faces.diagonal(dim1=-2, dim2=-1).transpose(1, 2).flatten(0, 1)
    return F.cross_entropy(scores, truth) + .6*hard + .3*F.cross_entropy(sides, truth.repeat_interleave(2))
