"""Trainable V7 comparison of registered imprints and multi-scale CNN features."""
import torch
from torch import nn
from torch.nn import functional as F

from pill_recognition.models.imprint_v7 import CHANNELS, PATCH_SIZE


class ImprintVerifier(nn.Module):
    """Learn where aligned strokes agree, and where a digit or symbol differs."""

    def __init__(self, augmentation="none"):
        super().__init__()
        self.augment = augmentation != "none"
        strength = {"none": 0., "light": .25, "strong": 1.}[augmentation]
        self.layers = nn.Sequential(
            nn.Conv2d(CHANNELS + 2, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.SiLU(), nn.Sequential(nn.AvgPool2d(2), nn.Dropout2d(.08 * strength)),
            nn.Conv2d(16, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.SiLU(), nn.Sequential(nn.AvgPool2d(2), nn.Dropout2d(.12 * strength)),
            nn.Conv2d(24, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(64, 24), nn.SiLU(), nn.Dropout(.15), nn.Linear(24, 1))

    def forward(self, patches):
        x = patches.reshape(-1, CHANNELS, PATCH_SIZE, PATCH_SIZE).float()
        if self.training and self.augment:
            # Apply identical spatial changes to both aligned images. Randomize
            # lighting polarity only for the signed maps, never their magnitudes.
            for axis in (-1, -2):
                flip = torch.rand(len(x), 1, 1, 1, device=x.device) < .5
                x = torch.where(flip, x.flip(axis), x)
            polarity = (torch.rand(len(x), 1, 1, 1, device=x.device) < .5).float() * 2 - 1
            x = torch.cat([x[:, :2] * polarity, x[:, 2:]], 1)
        signed = x[:, :1] - x[:, 1:2]
        magnitude = x[:, 2:3] - x[:, 3:4]
        x = self.layers(torch.cat([x, signed.abs(), magnitude.abs()], 1))
        pooled = torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)
        return self.head(pooled).reshape(patches.shape[:-1])


def assignments(faces):
    """Two possible one-to-one assignments, even if query sides are reversed."""
    return torch.stack([faces[..., 0, 0] + faces[..., 1, 1],
                        faces[..., 0, 1] + faces[..., 1, 0]], -1) * .5


def v6_prior(features):
    coarse, background, fine = features[..., 0], features[..., 1], features[..., 4]
    shape, color = features[..., 8], features[..., 9]
    cosine, bias = features[..., 14], features[..., 15]
    return cosine - .1 * bias + .6 * ((coarse + fine) * .5 - background) - .2 * shape - .1 * color


class PillMatcherV7(nn.Module):
    """Share one comparison function across all candidates and face combinations."""

    def __init__(self, augmentation="none"):
        super().__init__()
        self.imprint = ImprintVerifier(augmentation)
        self.register_buffer("center", torch.zeros(16))
        self.register_buffer("spread", torch.ones(16))
        self.fusion = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Dropout(.15),
                                    nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1))

    @torch.no_grad()
    def calibrate(self, train_features):
        # Estimate feature scales on training examples only.
        self.center.copy_(train_features.mean((0, 1, 2, 3)))
        self.spread.copy_(train_features.std((0, 1, 2, 3)).clamp_min(1e-4))

    def forward(self, features, patches):
        visual = self.imprint(patches)
        x = ((features - self.center) / self.spread).clamp(-4, 4)
        context = self.fusion(x).squeeze(-1)
        return visual, context


def rank_loss(features, visual, context):
    """Listwise loss plus per-side supervision on training pairs with known sides."""
    prior = v6_prior(features)
    # Prevent easy V5 matches on the training IDs from masking imprint errors.
    weight = torch.rand((len(prior), 1, 1, 1), device=prior.device) * 20
    combined = assignments(weight * prior + visual + context).amax(-1)
    # True reference is at slot zero during training. All other IDs are mined.
    targets = torch.zeros(len(prior), device=prior.device, dtype=torch.long)
    pair_loss = F.cross_entropy(combined, targets)
    # The other side of the same pill is never a negative.
    aligned = visual.diagonal(dim1=-2, dim2=-1).transpose(1, 2).flatten(0, 1)
    side_loss = F.cross_entropy(aligned, targets.repeat_interleave(2))
    return pair_loss + .5 * side_loss
