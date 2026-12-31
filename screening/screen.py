"""Run the three existing workflows on one registered specimen and claim."""

import argparse
import csv
import json
from pathlib import Path

from .calibrate import PACK, PILL, ROOT, SCALES, digest
from .fusion import WEIGHTS, compare, fuse, unavailable

SENSOR = ROOT / "spectral_analysis/data/processed/sensor"


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Missing or duplicate columns in {path.name}")
        result = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row in {path.name}")
            result.append({k: v.strip() for k, v in row.items()})
        return result


def unique(table, field, key):
    matches = [r for r in table if key and r[field] == key]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one enrolled {field} for {key!r}")
    return matches[0]


def photo(kit, file, link, owner, identifier, chosen):
    table = rows(kit / file)
    candidates = [r for r in table if owner and r[link] == owner]
    if chosen is None:
        if len(candidates) != 1:
            raise ValueError(f"Missing or multiple photos for this {link}. Select a {identifier}")
        chosen = candidates[0][identifier]
    row = unique(table, identifier, chosen)
    if not owner or row[link] != owner or row["qc"].lower() != "pass":
        raise ValueError(f"Wrong {link} or failed photo quality check")
    return row


def image(kit, path):
    path = (kit / path).resolve()
    if not path.is_file():
        raise ValueError("Missing image file")
    return path


def pill_result(kit, specimen, product, pair_id, scales):
    from pill_recognition.scripts.screen_imprint import screen

    expected = product["pill_id"]
    if digest(PILL / "selected.json") != scales["pill"]["sha256"]:
        raise ValueError("Rebuild pill scale for these weights")
    unique(
        rows(ROOT / "pill_recognition/data/processed/reference_pairs.csv"), "pilltype_id", expected
    )
    pair = photo(kit, "photos.csv", "sample_id", specimen["sample_id"], "pair_id", pair_id)
    result = screen(image(kit, pair["front_path"]), image(kit, pair["back_path"]))
    return compare("pill", result, expected, scales["pill"])


def package_result(kit, specimen, product, image_id, scales):
    from package_analysis.scripts.verify_interior import read_photo, verify

    panel = photo(
        kit, "packages.csv", "package_id", specimen["package_id"], "package_image_id", image_id
    )
    if product["gallery"] not in ("mobile", "pharmassist") or not product["package_name"]:
        raise ValueError("Missing package enrollment")
    if digest(PACK / "selected.npz") != scales["package"]["sha256"]:
        raise ValueError("Rebuild packaging scale for these weights")
    result = verify(
        read_photo(image(kit, panel["image_path"])),
        product["package_name"],
        source=product["gallery"],
    )
    return compare("package", result, product["package_name"], scales["package"])


def spectral_result(kit, sid, claim, model_dir, limits):
    from spectral_analysis.sensor import SETTINGS, calibrate, predictions, read_csv

    readings = read_csv(kit / "spectral_readings.csv")
    scans = readings[(readings.sample_id == sid) & (readings.reading_type == "sample")]
    if scans.empty:
        raise ValueError("No sensor scans for this tablet")
    if any(v is None for v in limits):
        raise ValueError("Supply measured QC limits for the sensor")
    if readings.reading_id.duplicated().any():
        raise ValueError("Duplicate reading ID")
    ids = set(scans.dark_id) | set(scans.white_id) | set(scans.reading_id)
    features = calibrate(readings[readings.reading_id.isin(ids)], *limits)
    if list(features.sample_id) != [sid]:
        raise ValueError("Spectral sample mismatch")
    settings = scans.iloc[0][SETTINGS].to_dict()
    (result,) = predictions(features, settings, model_dir, claim)
    if result["sample_id"] != sid:
        raise ValueError("Spectral prediction belongs to a different tablet")
    scale = {"median": result["validation_median"], "threshold": result["threshold"]}
    return compare("spectrum", result, claim, scale)


def attempt(fn, *args):
    try:
        return fn(*args)
    except FileNotFoundError as error:
        return unavailable("Missing input or model file: " + Path(error.filename or "unknown").name)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, csv.Error) as error:
        return unavailable(f"{type(error).__name__}: {error}")


def screen(
    kit,
    sample_id,
    claim,
    *,
    pair_id=None,
    package_image_id=None,
    model_dir=SENSOR,
    min_span=None,
    saturation=None,
    max_sd=None,
):
    # The true product and any authenticity fields in specimens.csv are deliberately ignored.
    try:
        specimen = unique(rows(kit / "specimens.csv"), "sample_id", sample_id)
        catalog = rows(kit / "catalog.csv")
        product = unique(catalog, "product_id", claim)
        if product["pill_id"]:
            unique(catalog, "pill_id", product["pill_id"])
        if product["package_name"]:
            unique(
                [r for r in catalog if r["gallery"] == product["gallery"]],
                "package_name",
                product["package_name"],
            )
        scales = json.loads(SCALES.read_text())
    except (OSError, ValueError, KeyError, csv.Error) as e:
        evidence = {name: unavailable(str(e)) for name in WEIGHTS}
    else:
        evidence = {
            "pill": attempt(pill_result, kit, specimen, product, pair_id, scales),
            "package": attempt(package_result, kit, specimen, product, package_image_id, scales),
            "spectrum": attempt(
                spectral_result, kit, sample_id, claim, model_dir, (min_span, saturation, max_sd)
            ),
        }
    return dict(sample_id=sample_id, claim=claim, **fuse(evidence))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--claim", required=True)
    parser.add_argument("--pair-id")
    parser.add_argument("--package-image-id")
    parser.add_argument("--model-dir", type=Path, default=SENSOR)
    for name in ("min-span", "saturation", "max-sd"):
        parser.add_argument("--" + name, type=float)
    print(json.dumps(screen(**vars(parser.parse_args())), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
