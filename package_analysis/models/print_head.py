"""Shared or region-specific binary print anomaly scoring on frozen features."""

import torch
from torch import nn

from package_analysis.training.print_audit.annotations import KINDS


class PrintHead(nn.Module):
    def __init__(self, width, specialized):
        super().__init__()
        out = len(KINDS) if specialized else 1
        self.layers = (
            nn.Sequential(nn.Linear(36, width), nn.SiLU(), nn.Dropout(0.12), nn.Linear(width, out))
            if width
            else nn.Linear(36, out)
        )

    def forward(self, x, region):
        raw = self.layers(x)
        return raw[:, 0] if raw.shape[1] == 1 else raw.gather(1, region[:, None])[:, 0]


def kind_ids(rows):
    return torch.tensor([KINDS.index(r["kind"]) for r in rows])


@torch.inference_mode()
def predict(rows, x, model):
    net = PrintHead(model["width"], model["specialized"])
    net.load_state_dict({k: torch.tensor(v) for k, v in model["weights"].items()})
    values = (
        (torch.as_tensor(x, dtype=torch.float32) - torch.tensor(model["mean"]))
        / torch.tensor(model["std"])
    ).clamp(-6, 6)
    return net.eval()(values, kind_ids(rows)).sigmoid().numpy()


def status(readable, expected, flags):
    if flags:
        return "Review"
    if not readable or set(readable) != set(expected):
        return "Inconclusive"
    return "No visual discrepancy detected"
