"""Compare subsets on the same registered test trials. Never impute missing modalities."""

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from .fusion import WEIGHTS, Evidence, fuse
from .screen import SENSOR, rows, screen, unique


def summarize(trials):
    if not trials:
        raise ValueError("No test trials")
    outputs = {}
    for size in range(1, 4):
        for subset in combinations(WEIGHTS, size):
            counts = Counter()
            for match, evidence in trials:
                decision = fuse(evidence, required=subset)["decision"]
                counts[match, decision] += 1
            tp = counts[False, "review"]
            fn = counts[False, "consistent"]
            tn = counts[True, "consistent"]
            fp = counts[True, "review"]
            dm = counts[True, "inconclusive"]
            dx = counts[False, "inconclusive"]
            n = len(trials)
            outputs["+".join(subset)] = dict(
                n=n,
                mismatches_flagged=tp,
                mismatches_passed=fn,
                matches_supported=tn,
                false_alerts=fp,
                unresolved_matches=dm,
                unresolved_mismatches=dx,
                coverage=(n - dm - dx) / n,
                correct_fraction=(tp + tn) / n,
                mismatch_detection=tp / (tp + fn + dx) if tp + fn + dx else None,
                matched_alert_rate=fp / (tn + fp + dm) if tn + fp + dm else None,
            )
    return outputs


def evaluate(kit, model_dir, **limits):
    from spectral_analysis.sensor import join_specimens, read_csv, split_digest

    cases = [row for row in rows(kit / "challenges.csv") if row["split"] == "test"]
    if not cases:
        raise ValueError("No labeled physical test trials. Collect specimens before evaluation.")
    specimens = read_csv(kit / "specimens.csv")
    join_specimens(specimens[["sample_id"]], specimens)
    ref = json.loads((model_dir / "reference.json").read_text())
    if ref.get("split_sha256") != split_digest(specimens):
        raise ValueError("Different field-kit splits from sensor training")
    meta = specimens.to_dict("records")
    seen = set()
    results = []
    details = []
    for case in cases:
        sid, claim = case["sample_id"], case["claimed_product_id"]
        specimen = unique(meta, "sample_id", sid)
        if specimen["split"] != "test" or case["presented_package_id"] != specimen["package_id"]:
            raise ValueError("Use only the original package and held-out tablet for claim trials")
        unique(cases, "trial_id", case["trial_id"])
        if (sid, claim) in seen:
            raise ValueError("Duplicate specimen and claim")
        seen.add((sid, claim))
        match = specimen["product_id"] == claim
        if not claim or case["expected_consistency"] != str(int(match)):
            raise ValueError("Check the expected consistency of this product claim")
        out = screen(
            kit,
            sid,
            claim,
            pair_id=case.get("pair_id") or None,
            package_image_id=case.get("package_image_id") or None,
            model_dir=model_dir,
            **limits,
        )
        results.append((match, {k: Evidence(**v) for k, v in out["evidence"].items()}))
        details.append(dict(trial_id=case["trial_id"], **out))
    return dict(
        specimens=len({sid for sid, _ in seen}), comparisons=summarize(results), trials=details
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("--model-dir", type=Path, default=SENSOR)
    for name in ("min-span", "saturation", "max-sd"):
        parser.add_argument("--" + name, type=float, required=True)
    try:
        print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2, allow_nan=False))
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
