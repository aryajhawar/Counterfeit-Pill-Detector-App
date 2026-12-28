"""Two-sided ResNet for direct labels or claimed-product comparison."""
import torch
from torch import nn

from .pill_cnn import PillCNN


class PillScreen(nn.Module):
    def __init__(self, compare=True):
        super().__init__()
        self.compare = compare
        self.encoder = PillCNN(pretrained=False)
        # The same weights are applied to both faces.
        self.head = nn.Sequential(nn.Linear(1024, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 1))

    def encode(self, front, back):
        return torch.stack([self.encoder.encode(front), self.encoder.encode(back)], dim=1)

    def classify(self, views, reference=None):
        if self.compare:
            if reference is None:
                raise ValueError("Both reference faces are required")
            direct = (views * reference).sum((1, 2))
            reverse = (views * reference.flip(1)).sum((1, 2))
            aligned = torch.where((reverse > direct)[:, None, None], reference.flip(1), reference)
            views = (views - aligned).abs()
        # Average both orderings so an arbitrary front/back assignment cannot change the score.
        x = torch.stack([views.flatten(1), views.flip(1).flatten(1)], dim=1)
        return self.head(x * 20).mean(1).squeeze(-1)

    def forward(self, front, back, ref_front=None, ref_back=None):
        if (ref_front is None) != (ref_back is None) or self.compare != (ref_front is not None):
            raise ValueError("Input images do not match the checkpoint task")
        ref = self.encode(ref_front, ref_back) if self.compare else None
        return self.classify(self.encode(front, back), ref)
