"""Direct comparison of a query with two competing imprint hypotheses."""
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
from torch import nn

from pill_recognition.models.pill_matcher_v8 import combine, search_windows, template, WINDOW


def register(query_maps, ref_maps, lookup, workers):
    """Return locally aligned probability maps and orientation evidence per side."""
    refs = np.stack([template(x) for x in ref_maps])
    n, k = lookup.shape

    def one(i):
        indices = (2 * lookup[i//2, :, None] + np.arange(2)).ravel()
        views = np.stack([search_windows(m) for m in query_maps[i]])
        responses = views @ refs[indices].T
        scores = responses.max(axis=1)
        best = responses.reshape(-1, len(indices)).argmax(axis=0)
        query = views.reshape(-1, refs.shape[1])[best]
        return query.astype(np.float16), scores.T

    with ThreadPoolExecutor(max_workers=workers) as pool:
        q, scores = zip(*pool.map(one, range(n*2)))
    q = np.stack(q).reshape(n, 2, k, 2, -1).transpose(0, 2, 1, 3, 4)
    scores = np.stack(scores).reshape(n, 2, k, 2, 4).transpose(0, 2, 1, 3, 4)
    return q, refs, scores


def match_sides(visual, scores):
    text = scores.max(-1) - .45 * scores.mean(-1)
    _, swap = combine(visual, text)
    return np.logical_xor(swap[:, :, None], np.arange(2)).astype(int)


def comparison_inputs(aligned, lookup, visual, pairs):
    """Each example has two candidates and two sides per candidate."""
    queries, templates, scores = aligned
    row = np.arange(len(lookup))[:, None, None]
    side = np.arange(2)
    orientation = match_sides(visual, scores)
    chosen = orientation[row, pairs[..., None], side]
    gather = row, pairs[..., None], side, chosen
    indices = 2 * lookup[row, pairs[..., None]] + chosen
    # Work in small chunks to bound memory on the full training set.
    q = queries[gather].astype(np.float32)
    r = templates[indices]
    q = q.reshape(*q.shape[:-1], WINDOW, WINDOW, -1)
    r = r.reshape(*r.shape[:-1], WINDOW, WINDOW, -1)
    other = r[:, ::-1]
    # Find locations where the two imprints differ and check both
    # alternatives against the same aligned query at those locations.
    dot = lambda x, y: np.sum(x*y, axis=-1)
    agreement = dot(q, r)
    rival = dot(q, other)
    shared = dot(r, other)
    disagreement = dot(r-other, r-other)
    energy_q = dot(q, q)
    energy_r = dot(r, r)
    local = np.stack([energy_q, energy_r, agreement, shared, disagreement,
                      agreement - rival, dot(q-r, q-r)], axis=3) * WINDOW**2
    # Summaries are side-specific and include a separate, sharper OCR match.
    strong_q, strong_r = q**2, r**2
    sharp = dot(strong_q, strong_r).sum((-1, -2)) / np.sqrt(
        (dot(strong_q, strong_q).sum((-1, -2)) + 1e-6) *
        (dot(strong_r, strong_r).sum((-1, -2)) + 1e-6))
    s = scores[gather]
    features = np.stack([s.max(-1), s.mean(-1), np.sort(s, axis=-1)[..., -2],
                         shared.sum((-1,-2)), rival.sum((-1,-2)), sharp,
                         energy_q.sum((-1,-2)), energy_r.sum((-1,-2))], axis=-1)
    return torch.from_numpy(local), torch.from_numpy(features)


class HeadToHead(nn.Module):
    """Shared candidate scorer with antisymmetric output and symmetric side pooling."""

    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(7, 12, 1), nn.SiLU(),
            nn.Conv2d(12, 16, 3, padding=1), nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
        )
        self.register_buffer("center", torch.zeros(8))
        self.register_buffer("scale", torch.ones(8))
        self.compare = nn.Sequential(nn.Linear(80, 32), nn.SiLU(),
                                     nn.Linear(32, 12), nn.SiLU(), nn.Linear(12, 1))

    def calibrate(self, train_features):
        self.center.copy_(train_features.mean((0, 1, 2)))
        self.scale.copy_(train_features.std((0, 1, 2)).clamp_min(.01))

    def forward(self, maps, features):
        x = maps.flatten(0, 2).clamp(-20, 20)
        if self.training:
            # Mirror all evidence together to avoid learning a preferred location.
            for axis in (2, 3):
                if torch.rand(()) < .5:
                    x = x.flip(axis)
        x = self.spatial(x)
        stats = torch.cat([x.mean((2, 3)), x.amax((2, 3))], dim=-1).reshape(len(maps), 2, 2, -1)
        scalar = ((features - self.center) / self.scale).clamp(-4, 4)
        x = torch.cat([stats, scalar], -1)
        scores = self.compare(torch.cat([x, x.flip(1)], -1)).squeeze(-1).mean(2)
        return scores[:, 0] - scores[:, 1]
