"""Experimental product visual profile. Supply the catalog claim or run V12 first."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pill_recognition.models import imprint_anomaly as imprint
from pill_recognition.models import product_profile as pp
from pill_recognition.models.dual_view import photo
from pill_recognition.models.multiscale_v7 import MultiScaleEncoder
from pill_recognition.scripts import screen_anomaly, screen_imprint
from pill_recognition.training.anomaly_data import MODEL as PAIR
from pill_recognition.training.imprint_data import (
    ENCODER,
    cached,
    character_maps,
    digest,
    gallery_data,
    get_device,
    setup,
)
from pill_recognition.training.imprint_data import MODEL as IMPRINT
from pill_recognition.training.pill_photos import prepare_photos
from pill_recognition.training.product_data import MODEL


def load(bank, checkpoint=MODEL):
    model = json.loads(Path(checkpoint).read_text())
    if (
        model["version"] != pp.VERSION
        or model["gallery_key"] != bank.key
        or model["imprint_sha256"] != digest(IMPRINT)
    ):
        raise ValueError(
            "Product model requires the original gallery and imprint model. Rebuild locally."
        )
    screen_imprint.load_model(IMPRINT)
    screen_anomaly.load_model(PAIR)
    if (
        set(model["cuts"]) != {"automatic", "supplied", "single"}
        or not all(0 <= v <= 1 for v in model["cuts"].values())
        or not all(
            np.shape(model[k]) == (53,) and np.isfinite(model[k]).all()
            for k in ("coef", "std", "mean")
        )
        or not np.isfinite(model["intercept"])
        or not np.all(np.asarray(model["std"]) > 0)
    ):
        raise ValueError("Invalid product parameters")
    profile = cached(
        "profiles_v1_" + bank.key, lambda: pp.profiles(bank.embeddings, bank.embeddings)
    )
    return model, profile


@torch.inference_mode()
def embed(paths):
    encoder = MultiScaleEncoder(ENCODER).eval()
    return torch.cat(
        [
            encoder(torch.stack([photo(p) for p in paths[i : i + 16]]))
            for i in range(0, len(paths), 16)
        ]
    ).numpy()


def supplied(paths, claims, bank, profile, model, workers=4, external=None):
    """Each claim is (query paths, candidate reference keys). Use only catalog rivals."""
    device = get_device()
    refs = bank.paths.ravel()
    vectors = bank.embeddings.reshape(len(refs), -1)
    ref_maps = character_maps(refs, False, device)[:, 0]
    q_vectors = embed(paths)
    q_maps = character_maps(np.asarray(paths), True, device)
    rivals = imprint.shortlist(q_vectors, vectors, q_maps, ref_maps)
    lookup = {name: i for i, name in enumerate(bank.ids)}
    if external:
        extra = np.array(list(external.values())).ravel()
        additional = embed(extra)
        for i, key in enumerate(external):
            if key in lookup:
                raise ValueError("Duplicate reference ID")
            lookup[key] = len(bank.ids) + i
        profile = np.vstack([profile, pp.profiles(additional.reshape(-1, 2, 896), bank.embeddings)])
        refs = np.concatenate([refs, extra])
        vectors = np.vstack([vectors, additional])
        ref_maps = np.concatenate([ref_maps, character_maps(extra, False, device)[:, 0]])
    expanded = []
    for group, products in claims:
        if not products or len(group) not in (1, 2):
            raise ValueError("Need a reference and one or two query photos")
        sides = [2 * lookup[k] + s for k in products for s in range(2)]
        if set(group) & set(refs[sides]):
            raise ValueError("Reference cannot also be the query")
        expanded.extend([sides] * len(group))
    if list(paths) != [p for group, _ in claims for p in group]:
        raise ValueError("Misaligned claim inputs")
    # Rectangular batching only. Discard padding before scoring.
    width = max(map(len, expanded))
    indices = np.column_stack([rivals, [r + [r[0]] * (width - len(r)) for r in expanded]])
    x = imprint.extract(paths, q_vectors, q_maps, refs, vectors, ref_maps, indices, workers)
    logits = pp.support(pp.features(x, profile[indices]), model)
    results = []
    start = 0
    for group, products in claims:
        stop = start + len(group)
        row = logits[start:stop]
        other = row[:, : imprint.WIDTH].max(1)
        scores = [
            float(
                pp.deviation(
                    row[:, imprint.WIDTH + 2 * i : imprint.WIDTH + 2 * i + 2],
                    other,
                    model["conflict"],
                )
            )
            for i in range(len(products))
        ]
        i = int(np.argmin(scores))
        results.append(
            decision(products[i], scores[i], "single" if len(group) == 1 else "supplied", model)
        )
        start = stop
    return results


def decision(key, score, mode, model):
    if not np.isfinite(score):
        raise ValueError("Non-finite result")
    cutoff = model["cuts"][mode]
    return dict(
        product=str(key),
        mode=mode,
        score=float(score),
        threshold=cutoff,
        flagged=bool(score >= cutoff),
        authenticity="undetermined",
    )


def screen(front, back=None, product=None, workers=4):
    if workers < 1 or (not product and not back):
        raise ValueError("Supply a product ID for one photo. At least one worker is required.")
    setup()
    bank = gallery_data()
    if product and product not in bank.ids:
        raise ValueError("Unknown catalog product ID")
    model, profile = load(bank)
    if product:
        with TemporaryDirectory() as temp:
            paths = prepare_photos([front, back] if back else [front], temp, set())
            return supplied(paths, [(paths, [product])], bank, profile, model, workers)[0]
    prior, data, _ = screen_imprint.screen(front, back, workers=workers, with_evidence=True)
    product = prior["identified"]
    i = np.searchsorted(bank.ids, product)
    raw = pp.score(
        pp.features(data.chosen, profile[2 * i : 2 * i + 2]),
        pp.features(data.alt, profile[data.ids]),
        model,
    )
    result = decision(product, pp.automatic(raw[0], prior["anomaly_score"]), "automatic", model)
    return dict(result, ambiguous_id=prior["ambiguous_id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--back", type=Path)
    parser.add_argument("--product", help="Exact ePillID pilltype_id")
    parser.add_argument("--workers", type=int, default=4)
    try:
        print(json.dumps(screen(**vars(parser.parse_args())), indent=2, allow_nan=False))
    except (ValueError, OSError) as e:
        parser.error(str(e))
