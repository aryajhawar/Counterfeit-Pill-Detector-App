"""Direct two-photo classification using a single frozen V5 ResNet-18."""
import hashlib
import math
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from pill_recognition.data.pill_dataset import image_transform
from pill_recognition.models.pill_cnn import PillCNN

ROOT = Path(__file__).resolve().parents[1]
ENCODER = ROOT / "weights/pill_cnn_metric_v5.pth"
PILOT = "dual_view_publication_v1"
VERIFIED = "dual_view_verified_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def photo(path):
    with Image.open(path) as image:
        return image_transform(image.convert("RGB"))


class DualViewCNN(nn.Module):
    def __init__(self, encoder_path=ENCODER):
        super().__init__()
        self.encoder = PillCNN(pretrained=False)
        self.encoder.load_state_dict(torch.load(encoder_path, map_location="cpu", weights_only=True))
        self.encoder.requires_grad_(False).eval()
        self.head = nn.Sequential(nn.Linear(2 * self.encoder.feature_dim, 128),
                                  nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 1))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # Keep batch statistics fixed, including during fitting.
        return self

    @torch.no_grad()
    def features(self, front, back):
        if front.shape != back.shape or front.ndim != 4 or front.shape[1] != 3:
            raise ValueError("Expected two matching batches of RGB photos")
        return torch.stack(self.encoder.encode(torch.cat((front, back))).chunk(2), dim=1)

    def classify(self, features):
        # Share the classifier across both face assignments and average logits.
        orders = torch.stack((features, features.flip(1)), dim=1)
        return self.head(orders.flatten(2)).squeeze(-1).mean(1)

    def forward(self, front, back):
        return self.classify(self.features(front, back))


def load_classifier(path, encoder_path=ENCODER):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("task") not in (PILOT, VERIFIED) or not state.get("dataset_sha256"):
        raise ValueError("Expected a dual-view research checkpoint")
    if state.get("encoder_sha256") != digest(encoder_path):
        raise ValueError("Wrong encoder for this classifier")
    model = DualViewCNN(encoder_path)
    model.head.load_state_dict(state["head"])
    if not math.isfinite(state["threshold"]) or not all(
            torch.isfinite(p).all() for p in model.state_dict().values()):
        raise ValueError("Invalid classifier weights or threshold")
    return model.eval(), state["task"], state["threshold"]
