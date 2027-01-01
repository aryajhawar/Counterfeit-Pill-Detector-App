"""Read a tightly cropped label, then compare the pill with its resolved reference."""

import argparse
import json
from pathlib import Path

import numpy as np

from pill_recognition.scripts import screen_product
from pill_recognition.scripts.evaluate_product_references import BOXES
from pill_recognition.scripts.prepare_published_pills import face
from pill_recognition.training.imprint_data import digest, setup
from screening.guidance.artwork import PILL, PRODUCT, read
from screening.guidance.fit import CHOICES, SELECTED, WEIGHTS, decide, dependencies
from screening.guidance.reader import enroll, inspect, read_photo, resolve


def load():
    model = json.loads(SELECTED.read_text())
    if (
        model["policy"] not in CHOICES
        or model["weight"] not in WEIGHTS
        or not np.isfinite(model["threshold"])
        or model["dependencies"] != dependencies()
    ):
        raise ValueError("Incompatible package-guidance calibration")
    return model


def rx_reference(code, folder):
    import cv2

    if code not in BOXES:
        raise ValueError("No external product reference")
    root = PILL / "data/raw/rximage"
    table = {r["ndc11"]: r for r in read(root / "table.csv")}
    path = root / table[code]["RXBASE 600"]
    expected = {r["key"]: r["sha256"] for r in read(PRODUCT / "references.csv")}
    if digest(path) != expected[code]:
        raise ValueError("Unrecognized RxImage source")
    source = cv2.imread(str(path))
    paths = []
    for i, box in enumerate(BOXES[code]):
        p = Path(folder) / f"{code}-{i}.png"
        if not cv2.imwrite(str(p), face(source, box)):
            raise OSError(p)
        paths.append(p)
    return tuple(paths)


def check(package, front, back=None, workers=4, accurate=False):
    from tempfile import TemporaryDirectory

    from pill_recognition.training.pill_photos import prepare_photos

    setup()
    if workers < 1:
        raise ValueError("Expected at least one worker")
    model = load()
    rows, art = enroll()
    facts = inspect([read_photo(package)], rows, art, accurate)[0]
    status = resolve(facts, model["policy"])
    out = dict(authenticity="undetermined", package=facts, decision="inconclusive", reason=status)
    if status != "resolved":
        return out
    chosen = next(r for r in rows if r["ndc"] == facts["top"])
    pill_id = chosen["pill_id"]
    out.update(reference=chosen["names"], labelers=chosen["labelers"], pill_id=pill_id)
    if back and pill_id:
        prior = screen_product.screen(front, back, workers=workers)
        claim = screen_product.screen(front, back, product=pill_id, workers=workers)
        result = decide(
            dict(observed=pill_id, automatic=prior["score"], supplied=claim["score"]), facts, model
        )
        return dict(out, **result, automatic=prior, claimed=claim, threshold=model["threshold"])
    # Single views and out-of-gallery RxImage templates retain the previously
    # frozen product verifier. They cannot use the two-view calibration.
    if pill_id:
        claim = screen_product.screen(front, product=pill_id, workers=workers)
    elif facts["top"] in BOXES:
        bank = screen_product.gallery_data()
        verifier, profile = screen_product.load(bank)
        with TemporaryDirectory() as folder:
            code = facts["top"]
            paths = prepare_photos([front, back] if back else [front], folder, set())
            refs = {code: rx_reference(code, folder)}
            claim = screen_product.supplied(
                paths, [(paths, [code])], bank, profile, verifier, workers, refs
            )[0]
    else:
        return dict(out, reason="unmapped")
    return dict(
        out,
        decision="review" if claim["flagged"] else "consistent",
        reason="reference_only",
        claimed=claim,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--front", type=Path, required=True)
    p.add_argument("--back", type=Path)
    p.add_argument(
        "--accurate", action="store_true", help="Use the exploratory accurate OCR reader"
    )
    p.add_argument("--workers", type=int, default=4)
    try:
        print(json.dumps(check(**vars(p.parse_args())), indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
