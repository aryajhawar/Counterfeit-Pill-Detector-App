"""Two separate tasks on frozen V12 features. A visual mismatch is not a counterfeit label."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VISUAL_TASK = "v12_reference_inconsistency"
AUTH_TASK = "v12_verified_counterfeit"


class BinaryHead(nn.Module):
    """Regularized linear head for small datasets, fitted on training features only."""
    def __init__(self, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.linear = nn.Linear(width, 1)

    def forward(self, x):
        z = ((x - self.center)/self.scale).clamp(-5, 5)
        return self.linear(z).squeeze(-1)


def fit_head(x, labels):
    if x.ndim != 2 or labels.shape != (len(x),) or not torch.isfinite(x).all():
        raise ValueError("Invalid samples")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("Both classes are required")
    model = BinaryHead(x.shape[-1])
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(.001))
    nn.init.zeros_(model.linear.weight)
    nn.init.zeros_(model.linear.bias)
    opt = torch.optim.LBFGS(model.parameters(), max_iter=80, line_search_fn="strong_wolfe")
    weight = (labels == 0).sum() / (labels == 1).sum()

    def objective():
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x), labels.float(), pos_weight=weight)
        loss = loss + .02 * model.linear.weight.square().sum()
        loss.backward()
        return loss

    opt.step(objective)
    return model.eval()


def authenticity_features(x, gaps):
    # Always compare against the model's own first choice, including during training.
    return torch.cat([x[:, 0], x[:, 1], torch.as_tensor(gaps, dtype=x.dtype)[:, None]], 1)


def visual_decision(winner, gap, discrepancy, limits, claim=None):
    if not np.isfinite([gap, discrepancy]).all() or gap < 0:
        raise ValueError("Invalid screening evidence")
    if gap <= limits["min_gap"]:
        return "inconclusive", "The closest two references are too similar in score."
    if claim is not None and claim != winner:
        return "review", "The closest reference differs from the claimed product."
    if discrepancy >= limits["max_discrepancy"]:
        return "review", "The two views have unusually weak agreement with the best reference."
    return "visual_match", "Both views passed the visual comparison with the closest reference."


def load_head(path, task, depends, width):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck.get("task") != task or ck.get("depends") != depends:
        raise ValueError(f"Expected a {task} checkpoint trained with the current V12 and gallery")
    model = BinaryHead(width)
    model.load_state_dict(ck["state"])
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()) or (model.scale <= 0).any():
        raise ValueError("Invalid screening weights")
    if task == VISUAL_TASK:
        limits = ck["limits"]
        if not np.isfinite([limits["min_gap"], limits["max_discrepancy"]]).all() or limits["min_gap"] < 0:
            raise ValueError("Invalid visual limits")
        return model.eval(), limits
    if not ck.get("manifest_sha256") or not np.isfinite(ck["threshold"]):
        raise ValueError("Missing verification manifest digest or invalid threshold")
    return model.eval(), ck["threshold"]


def authenticity_decision(status, score, threshold):
    """Abstain on ambiguous matches or conflicting evidence for a genuine prediction."""
    if not np.isfinite([score, threshold]).all():
        raise ValueError("Invalid authenticity score")
    if status == "inconclusive":
        return "undetermined"
    if score >= threshold:
        return "counterfeit"
    return "genuine" if status == "visual_match" else "undetermined"
