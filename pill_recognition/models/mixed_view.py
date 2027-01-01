"""One or two masked pill faces. Research scores measure publication labels only."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from pill_recognition.data.pill_dataset import image_transform
from pill_recognition.models.dual_view import ENCODER, ROOT, digest
from pill_recognition.models.pill_cnn import PillCNN

WEIGHTS = ROOT / "weights/mixed_view_pilot.pth"
TASK = "published_mixed_view_v1"
POLICIES = ("rgb", "gray", "equalized", "center_rgb", "center_gray")


def transform(path, policy):
    """All inputs must already be oriented, background-masked 224px crops."""
    im = cv2.imread(str(path))
    if im is None or im.shape != (224, 224, 3):
        raise ValueError("Expected a masked 224x224 pill face")
    if policy == "mask":
        im = np.uint8(im.max(axis=2) > 0) * 255
    elif policy not in POLICIES:
        raise ValueError("Unknown transform")
    if policy.startswith("center"):
        # Preserve aspect ratio and remove most of the mask.
        im = im[64:160, 64:160]
    if policy in ("gray", "equalized", "center_gray"):
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if policy == "equalized":
            inside = im > 0
            im = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(im)
            im[~inside] = 0
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return image_transform(Image.fromarray(im).convert("RGB"))


def backbone(path=ENCODER):
    net = PillCNN(pretrained=False)
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return net.backbone.requires_grad_(False).eval()


@torch.no_grad()
def cache(net, images):
    """Factor the last block so folds share only frozen pre-trained computation."""
    if net.training:
        raise ValueError("Encoder must use fixed running statistics")
    skip = nn.Sequential(*list(net.children())[:-3])(images)
    skip = net.layer4[0](skip)
    last = net.layer4[1]
    h = last.relu(last.bn1(last.conv1(skip)))
    return skip + last.bn2(last.conv2(h)), h


def pool(logits, owners, n):
    totals = logits.new_zeros(n).index_add(0, owners, logits)
    counts = torch.bincount(owners, minlength=n)
    if len(counts) != n or not ((counts >= 1) & (counts <= 2)).all():
        raise ValueError("Each example requires one or two real faces")
    return totals / counts


class MixedViewHead(nn.Module):
    """Optionally adapt the final ResNet block with a low-rank convolution."""

    def __init__(self, rank=4):
        super().__init__()
        self.classifier = nn.Linear(512, 1)
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        self.adapter = None
        if rank:
            self.adapter = nn.Sequential(
                nn.Conv2d(512, rank, 1, bias=False), nn.Conv2d(rank, 512, 1, bias=False)
            )
            nn.init.zeros_(self.adapter[1].weight)

    def forward(self, features, owners, n):
        z, h = features
        if self.adapter is not None:
            z = z + self.adapter(h)
        embedding = F.normalize(F.relu(z).mean((2, 3)), dim=1)
        return pool(self.classifier(embedding).flatten(), owners, n)


@torch.no_grad()
def screen(paths, checkpoint=WEIGHTS, encoder=ENCODER):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        state.get("task") != TASK
        or state.get("encoder_sha256") != digest(encoder)
        or not state.get("inventory_sha256")
    ):
        raise ValueError("Wrong pilot or encoder")
    head = MixedViewHead(state["rank"])
    head.load_state_dict(state["head"])
    images = torch.stack([transform(p, state["policy"]) for p in paths])
    if len(paths) == 2 and torch.equal(images[0], images[1]):
        raise ValueError("Repeated face. Supply just one image.")
    score = head.eval()(
        cache(backbone(encoder), images), torch.zeros(len(paths), dtype=torch.long), 1
    ).item()
    if not np.isfinite(score):
        raise ValueError("Invalid model score")
    return dict(
        task=TASK,
        views=len(paths),
        logit=score,
        publication_flag=score >= 0,
        authenticity="undetermined",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("faces", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.faces) not in (1, 2):
        parser.error("Supply one or two masked faces")
    print(json.dumps(screen(args.faces)))
