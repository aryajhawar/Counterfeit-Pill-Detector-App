"""Reproduce unpaired image checks and clearly separate simulated policy examples."""

import json
from collections import Counter, defaultdict
from itertools import product

from .calibrate import HERE, PACK, PILL, SCALES, digest
from .fusion import WEIGHTS, Evidence, compare, fuse, unavailable
from .screen import rows


def replay():
    scales = json.loads(SCALES.read_text())
    if any(
        digest(folder / file) != scales[name]["sha256"]
        for name, folder, file in (
            ("pill", PILL, "selected.json"),
            ("package", PACK, "selected.npz"),
        )
    ):
        raise ValueError("Model changed. Rebuild validation scales and saved predictions.")
    counts = defaultdict(Counter)
    partial = Counter()

    def record(name, group, item):
        counts[group][item.status] += 1
        out = fuse({name: item})
        if out["decision"] == "consistent" or out["consistency_index"] is not None:
            raise AssertionError("Incomplete evidence produced a complete result")
        partial[out["decision"]] += 1

    for r in rows(PILL / "test.csv"):
        row = dict(
            identified=r["identified"],
            anomaly_score=float(r["anomaly_score"]),
            ambiguous_id=bool(int(r["ambiguous_id"])),
            threshold=scales["pill"]["threshold"],
        )
        item = compare("pill", row, r["front_product"], scales["pill"])
        record("pill", "pill_" + r["condition"], item)
    for gallery in ("mobile", "pharmassist"):
        for r in rows(PACK / f"{gallery}_predictions.csv"):
            for key, col, claim in [
                ("match", "positive", "product"),
                ("wrong", "negative", "wrong_claim"),
            ]:
                row = dict(
                    closest=r["predicted"],
                    score=float(r[col]),
                    claim=r[claim],
                    result=r[key + "_decision"],
                    threshold=scales["package"]["threshold"],
                )
                item = compare("package", row, r[claim], scales["package"])
                record("package", gallery + "_" + key, item)
    return dict(
        single_modality_counts=counts,
        partial_screen_decisions=partial,
        linked_three_way_cases=0,
        fused_accuracy=None,
    )


def simulated():
    states = [
        Evidence("support", "illustrative", 90),
        Evidence("review", "illustrative", 35),
        unavailable("illustrative missing or unreliable input"),
    ]
    counts = Counter()
    for inputs in product(states, repeat=3):
        counts[fuse(dict(zip(WEIGHTS, inputs)))["decision"]] += 1
    cases = {}
    for name, scores in [
        ("all_support", (88, 92, 90)),
        ("spectral_conflict", (88, 92, 35)),
        ("missing_spectrum", (88, 92, None)),
        ("missing_package_with_alert", (88, None, 35)),
    ]:
        inputs = {
            k: unavailable("illustrative missing input")
            if s is None
            else Evidence("support" if s >= 50 else "review", "illustrative", s)
            for k, s in zip(WEIGHTS, scores)
        }
        result = fuse(inputs)
        cases[name] = dict(
            inputs=dict(zip(WEIGHTS, scores)),
            decision=result["decision"],
            consistency_index=result["consistency_index"],
            disagreement=result["disagreement"],
        )
    return dict(simulated_only=True, policy_state_counts=counts, examples=cases)


if __name__ == "__main__":
    for name, data in [("unpaired", replay()), ("simulated", simulated())]:
        payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
        (HERE / f"evaluation/{name}.json").write_text(payload)
        print(payload)
