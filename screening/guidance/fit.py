"""Calibrate package-guided screening on validation only. No authenticity labels."""

import hashlib
import json
from itertools import product

import numpy as np

from screening.guidance.artwork import INVENTORY, OUT, PRODUCT, read, write
from screening.guidance.reader import PACK, resolve

CHOICES = ("both", "printed", "corroborated", "either")
WEIGHTS = (0.2, 0.4, 0.6, 0.8, 1.0)
CONDITIONS = ("matched", "lookalike", "random", "wrong_package")
SELECTED = OUT / "selected.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dependencies():
    return {
        "labels": digest(INVENTORY),
        "package": digest(PACK / "selected.npz"),
        "pill": digest(PRODUCT / "selected.json"),
    }


def combine(automatic, supplied, weight, cuts):
    # Center the two score scales at their original thresholds before blending.
    if not 0 <= float(automatic) <= 1 or not 0 <= float(supplied) <= 1 or weight not in WEIGHTS:
        raise ValueError("Invalid anomaly evidence")
    return weight * (float(supplied) - cuts["supplied"]) + (1 - weight) * (
        float(automatic) - cuts["automatic"]
    )


def decide(data, facts, model):
    status = resolve(facts, model["policy"])
    if status != "resolved" or not data["observed"]:
        return dict(
            decision="inconclusive", reason=status if status != "resolved" else "unmapped", score=""
        )
    score = combine(data["automatic"], data["supplied"], model["weight"], model["cuts"])
    return dict(
        decision="review" if score >= model["threshold"] else "consistent",
        reason="guided",
        score=score,
    )


def run(rows, facts, model):
    return [dict(r, **decide(r, facts[r["package"]], model)) for r in rows]


def metrics(predictions):
    result = {}
    for kind in CONDITIONS:
        group = [p for p in predictions if p["condition"] == kind]
        scored = [p for p in group if p["decision"] != "inconclusive"]
        result[kind] = dict(
            total=len(group),
            resolved=len(scored),
            flags=sum(p["decision"] == "review" for p in scored),
            automatic=sum(int(p["prior"]) for p in scored),
            imprint=sum(int(p["imprint"]) for p in scored),
        )
    return result


def fit(rows, facts, cuts):
    if not rows or any(facts[r["package"]]["split"] != "val" for r in rows):
        raise ValueError("Only validation rows may enter selection")
    trials = []
    for i, (policy, weight) in enumerate(product(CHOICES, WEIGHTS), 1):
        prototype = dict(trial=i, policy=policy, weight=weight, cuts=cuts, threshold=0.0)
        base = run(rows, facts, prototype)
        active = [p for p in base if p["decision"] != "inconclusive"]
        scores = np.array([p["score"] for p in active])
        kinds = np.array([p["condition"] for p in active], dtype=str)
        best = None
        # Inconclusive decisions receive no credit. Every missed mismatch
        # costs the same whether it was cleared or left unreadable.
        for threshold in sorted(set([0.0] + scores.tolist() + [1.01])):
            flag = scores >= threshold
            n = int((kinds == "matched").sum())
            fp, hard, random, wrong = [int(flag[kinds == k].sum()) for k in CONDITIONS]
            if fp > n * 0.05:
                continue
            key = (n + 3 * hard + random + 2 * wrong - 6 * fp, hard, -fp, -abs(threshold))
            if best is None or key > best[0]:
                best = key, threshold
        params = dict(prototype, threshold=best[1])
        trials.append(
            dict(**params, utility=best[0][0], validation=metrics(run(rows, facts, params)))
        )
    winner = max(
        trials, key=lambda m: (m["utility"], m["validation"]["matched"]["resolved"], -m["trial"])
    )
    if not winner["validation"]["matched"]["resolved"] or winner["threshold"] > 1:
        raise ValueError("No usable package-guided model")
    return winner, trials


def summarize(rows, facts, split, model, folder=OUT):
    results = run(rows, facts, model)
    write(folder / f"{split}.csv", results)
    subset = {key: f for key, f in facts.items() if f["split"] == split}
    resolved = [k for k, f in subset.items() if resolve(f, model["policy"]) == "resolved"]
    stats = dict(
        packages=len(subset),
        resolved=len(resolved),
        incorrect=sum(subset[k]["top"] != k for k in resolved),
        conditions=metrics(results),
    )
    # Paired difference on resolved matches only, with the product as the resampling unit.
    groups = {}
    for r in results:
        if r["condition"] == "matched" and r["decision"] != "inconclusive":
            groups.setdefault(r["front_product"], []).append(
                int(r["decision"] == "review") - int(r["prior"])
            )
    if groups:
        counts = np.array([len(v) for v in groups.values()])
        delta = np.array([sum(v) for v in groups.values()])
        idx = np.random.default_rng(913).integers(len(groups), size=(10000, len(groups)))
        rates = delta[idx].sum(1) / counts[idx].sum(1)
        stats["matched_fp_delta_vs_auto"] = dict(
            products=len(groups),
            change=float(delta.sum() / counts.sum()),
            interval=np.quantile(rates, [0.025, 0.975]).tolist(),
        )
    return stats


def dump(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def main():
    facts = json.loads((OUT / "evidence.json").read_text())
    cuts = json.loads((PRODUCT / "selected.json").read_text())["cuts"]
    val = read(OUT / "val_inputs.csv")
    model, trials = fit(val, {k: v for k, v in facts.items() if v["split"] == "val"}, cuts)
    dump("trials.json", trials)
    dump("selected.json", dict(**model, dependencies=dependencies()))
    results = {
        s: summarize(read(OUT / f"{s}_inputs.csv"), facts, s, model) for s in ("val", "test")
    }
    dump("results.json", results)
    print("Selected", model["trial"], model["policy"], model["weight"], results["test"])


if __name__ == "__main__":
    main()
