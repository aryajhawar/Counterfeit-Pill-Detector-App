"""Shared ResNet-18 descriptors and a symmetric comparison of two pill faces."""

import cv2
import numpy as np
import torch
from torch import nn


def view(path, enhance):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Missing {path}")
    if enhance:
        y, x = [np.flatnonzero(img.mean(axis=a) > 3) for a in ((1, 2), (0, 2))]
        img = img[y[0] : y[-1] + 1, x[0] : x[-1] + 1]
        if img.shape[0] > img.shape[1]:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        img = cv2.resize(img, (224, 160), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        residual = gray - cv2.GaussianBlur(gray, (0, 0), 7)
        detail = residual / np.sqrt(cv2.GaussianBlur(residual**2, (0, 0), 10) + 25)
        return np.repeat(np.clip(0.5 + 0.22 * detail, 0, 1)[..., None], 3, -1)
    return (
        cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        .copy()
        .astype(np.float32)
        / 255
    )


@torch.inference_mode()
def encode(paths, encoder, device, enhance=True):
    out = []
    for i in range(0, len(paths), 64):
        x = np.stack([view(p, enhance) for p in paths[i : i + 64]])
        x -= np.array([0.485, 0.456, 0.406], np.float32)
        x /= np.array([0.229, 0.224, 0.225], np.float32)
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device)
        a = encoder(x)
        if enhance:
            b = encoder(x.flip((2, 3)))
            a = (a + b) * 0.5
        out.append(a.cpu())
    return torch.cat(out).numpy()


def similarities(q, g):
    return np.stack(
        [
            (q[:, None, :, None, a:b] * g[:, :, None, :, a:b]).sum(-1)
            for a, b in ((0, 128), (128, 384), (384, 896))
        ],
        axis=-1,
    )


def pool(x):
    """Joint alignment with the stronger and weaker side retained separately."""
    direct = np.stack([x[:, :, 0, 0], x[:, :, 1, 1]], axis=2)
    cross = np.stack([x[:, :, 0, 1], x[:, :, 1, 0]], axis=2)

    # Original global cosine and registered local imprint correlation.
    def score(pair):
        return (pair[..., 2] + 0.4 * pair[..., 9]).sum(2)

    weight = 1 / (1 + np.exp(np.clip(12 * (score(cross) - score(direct)), -40, 40)))

    def stats(pair):
        return np.concatenate([pair.mean(2), np.abs(pair[:, :, 0] - pair[:, :, 1])], axis=-1)

    return weight[..., None] * stats(direct) + (1 - weight[..., None]) * stats(cross)


class PairHead(nn.Module):
    def __init__(self, dim, width):
        super().__init__()
        self.layers = (
            nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Dropout(0.15), nn.Linear(width, 1))
            if width
            else nn.Linear(dim, 1)
        )

    def forward(self, x):
        return self.layers(x).squeeze(-1)
