"""Fit a reference discrepancy score. All negatives are wrong IDs, never labeled fakes."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from pill_recognition.models.authenticity import VISUAL_TASK, fit_head, visual_decision
from pill_recognition.training.screen_features import DATA, ROOT, VISUAL, fingerprint, ranked, training, unlabeled


def mixed_pairs(df, count=32):
    """Stress test only. Pair each sampled front with a different product's back."""
    rng = np.random.default_rng(812)
    indices = rng.choice(len(df), min(len(df), count), replace=False)
    pairs = []
    for i in indices:
        row = df.iloc[i]
        choices = np.flatnonzero(df.pilltype_id.to_numpy() != row.pilltype_id)
        other = df.iloc[rng.choice(choices)]
        pairs.append((ROOT/row.front_path, ROOT/other.back_path))
    return pairs


@torch.no_grad()
def evaluate(model, limits, batch, truth=None):
    ids, gaps, x = batch
    discrepancy = model(x[:, 0]).numpy()
    outcomes = [visual_decision(label, gap, value, limits)[0]
                for label, gap, value in zip(ids[:, 0], gaps, discrepancy)]
    details = pd.DataFrame(dict(predicted=ids[:, 0], gap=gaps, discrepancy=discrepancy, screen=outcomes))
    summary = dict(n=len(details), **{k:int((details.screen == k).sum())
                                      for k in ("review", "visual_match", "inconclusive")})
    if truth is not None:
        details["pilltype_id"] = truth
        matches = details.screen == "visual_match"
        summary["wrong_id_among_visual_matches"] = int((matches & (ids[:, 0] != truth)).sum())
        summary["correct_id_overall"] = int((ids[:, 0] == truth).sum())
    return details, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mixed-controls", type=int, default=32)
    args = parser.parse_args()
    if args.workers < 1 or args.mixed_controls < 0:
        parser.error("Invalid worker or control count")
    features, train_ids = training(args.workers)
    labels = torch.ones(features.shape[:2])
    labels[:, 0] = 0
    model = fit_head(features.flatten(0, 1), labels.flatten())
    val_path = DATA/"val_pairs.csv"
    val = pd.read_csv(val_path)
    if set(train_ids) & set(val.pilltype_id):
        raise ValueError("Training and validation overlap")
    batch = ranked(val_path, args.workers)
    # Reference-relative guardrails, not probabilities of authenticity.
    anomaly = model(batch[2][:, 0]).detach().numpy()
    limits = {"max_discrepancy": float(np.quantile(anomaly, .95)),
              "min_gap": float(np.quantile(batch[1], .10))}
    VISUAL.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(task=VISUAL_TASK, state=model.state_dict(), limits=limits,
                    depends=fingerprint()), VISUAL)
    out = ROOT/"evaluation/screening"
    out.mkdir(exist_ok=True, parents=True)
    report = dict(task=VISUAL_TASK, train_pairs=len(features), wrong_references=int(labels.sum()),
                  thresholds=limits, verified_counterfeit_samples=0)
    rows, report["validation"] = evaluate(model, limits, batch, val.pilltype_id.to_numpy())
    rows.to_csv(out/"v12_screen_val.csv", index=False)
    test_path = DATA/"test_pairs.csv"
    test = pd.read_csv(test_path)
    if (set(train_ids) | set(val.pilltype_id)) & set(test.pilltype_id):
        raise ValueError("Test product overlap")
    rows, report["test"] = evaluate(model, limits, ranked(test_path, args.workers),
                                    test.pilltype_id.to_numpy())
    rows.to_csv(out/"v12_screen_test.csv", index=False)
    print(report, flush=True)
    if args.mixed_controls:
        pairs = mixed_pairs(test, args.mixed_controls)
        rows, report["mixed_product_controls"] = evaluate(model, limits, unlabeled(pairs, args.workers))
        rows["front_path"], rows["back_path"] = zip(*[(a.relative_to(ROOT), b.relative_to(ROOT))
                                                      for a, b in pairs])
        rows.to_csv(out/"v12_screen_mixed.csv", index=False)
    text = json.dumps(report, indent=2, allow_nan=False)
    (out/"v12_screen.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
