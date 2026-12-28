"""Pill-only verification using both faces and aligned imprint differences."""
import torch
from torch import nn
from pill_recognition.models.pill_matcher_v7 import assignments


class ClaimVerifier(nn.Module):
    """Score each product identically. Pool both legal front/back assignments."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.SiLU(),
            nn.MaxPool2d(2), nn.Conv2d(16, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.SiLU(),
        )
        self.side = nn.Sequential(nn.Linear(80, 48), nn.SiLU(), nn.Dropout(.15), nn.Linear(48, 1))
        self.register_buffer("center", torch.zeros(16))
        self.register_buffer("scale", torch.ones(16))

    def calibrate(self, features):
        self.center.copy_(features.mean((0, 1, 2, 3)))
        self.scale.copy_(features.std((0, 1, 2, 3)).clamp_min(1e-4))

    def forward(self, features, patches):
        # Signed intensity and gradient magnitude, in the same aligned frame.
        pair = patches.reshape(-1, 2, 2, 32, 32).float()
        if self.training:
            # Augment query and reference together, preserving stroke correspondence.
            for axis in (-1, -2):
                if torch.rand(()) < .5:
                    pair = pair.flip(axis)
        a, b = pair.unbind(2)
        pooled = self.conv(torch.cat([(a-b).abs(), (a+b)*.5, a*b], 1))
        stats = ((features - self.center) / self.scale).clamp(-4, 4)
        x = torch.cat([pooled.mean((2, 3)), pooled.amax((2, 3)), stats.reshape(-1, 16)], 1)
        faces = self.side(x).reshape(features.shape[:-1])
        # A soft maximum gives both alignments gradients when the imprint is ambiguous.
        return torch.logsumexp(assignments(faces), -1)
