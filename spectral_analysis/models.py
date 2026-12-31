"""One-dimensional spectral models. Features always follow wavelength order."""

import json

import numpy as np
import torch
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn

BASELINES = ("svm", "forest", "mlp")


def transform(x, profile):
    if profile not in ("raw", "snv", "smooth", "slope", "snv_slope"):
        raise ValueError(profile)
    if not np.isfinite(x).all() or (x.std(axis=1) < 1e-10).any():
        raise ValueError("Invalid or flat spectrum")
    if profile.startswith("snv"):
        x = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    if profile == "smooth" or profile.endswith("slope"):
        x = savgol_filter(x, 11, 2, deriv=int(profile.endswith("slope")), axis=1)
    return x


def network(kind, bands, classes, width=16, kernel=5):
    if kind == "mlp":
        return nn.Sequential(
            nn.Linear(bands, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, classes),
        )
    if kind != "cnn":
        raise ValueError(kind)
    return nn.Sequential(
        nn.Unflatten(1, (1, bands)),
        nn.Conv1d(1, width, kernel, padding=kernel // 2),
        nn.ReLU(),
        nn.AvgPool1d(2),
        nn.Conv1d(width, width * 2, kernel, padding=kernel // 2),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(min(12, bands // 2)),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(width * 2 * min(12, bands // 2), classes),
    )


class Model:
    def __init__(self, kind, profile="raw", width=16, kernel=5):
        self.config = dict(kind=kind, profile=profile, width=width, kernel=kernel)
        self.scaler = StandardScaler()

    def fit(self, x, y):
        torch.manual_seed(2026)
        self.bands = x.shape[1]
        self.classes = len(np.unique(y))
        if self.classes < 2 or not np.array_equal(np.unique(y), np.arange(self.classes)):
            raise ValueError("Expected contiguous class indices")
        x = self.scaler.fit_transform(transform(x, self.config["profile"]))
        kind = self.config["kind"]
        if kind == "svm":
            self.model = SVC(class_weight="balanced").fit(x, y)
        elif kind == "forest":
            self.model = RandomForestClassifier(
                n_estimators=200, random_state=2026, class_weight="balanced"
            ).fit(x, y)
        else:
            self.model = network(
                kind, self.bands, self.classes, self.config["width"], self.config["kernel"]
            )
            loss = nn.CrossEntropyLoss(weight=torch.tensor(1 / np.bincount(y), dtype=torch.float32))
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.002)
            x = torch.tensor(x, dtype=torch.float32)
            y = torch.tensor(y, dtype=torch.long)
            for _ in range(24):
                for batch in torch.randperm(len(y)).split(64):
                    optimizer.zero_grad()
                    loss(self.model(x[batch]), y[batch]).backward()
                    optimizer.step()
            self.model.eval()
        return self

    @torch.no_grad()
    def predict(self, x):
        x = self.scaler.transform(transform(x, self.config["profile"]))
        if isinstance(self.model, nn.Module):
            return self.model(torch.tensor(x, dtype=torch.float32)).argmax(1).numpy()
        return self.model.predict(x)

    def save_cnn(self, path, wavelengths, labels, domain):
        if self.config["kind"] != "cnn":
            raise ValueError("CNN required")
        info = dict(
            config=self.config,
            wavelengths=list(map(float, wavelengths)),
            labels=list(map(str, labels)),
            domain=domain,
            mean=self.scaler.mean_.tolist(),
            scale=self.scaler.scale_.tolist(),
        )
        arrays = {
            name: tensor.detach().cpu().numpy() for name, tensor in self.model.state_dict().items()
        }
        np.savez_compressed(path, metadata=json.dumps(info), **arrays)


def load_cnn(path, wavelengths, domain):
    with np.load(path, allow_pickle=False) as archive:
        state = json.loads(archive["metadata"].item())
        weights = {
            name: torch.from_numpy(archive[name]) for name in archive.files if name != "metadata"
        }
    if domain != state["domain"] or not np.array_equal(wavelengths, state["wavelengths"]):
        raise ValueError("Wrong measurement domain or wavelength grid")
    model = Model(**state["config"])
    model.scaler.mean_ = np.array(state["mean"])
    model.scaler.scale_ = np.array(state["scale"])
    model.scaler.n_features_in_ = len(wavelengths)
    model.model = network(
        "cnn",
        len(wavelengths),
        len(state["labels"]),
        state["config"]["width"],
        state["config"]["kernel"],
    )
    model.model.load_state_dict(weights)
    model.model.eval()
    return model, state["labels"]
