"""Fit a dual-view ResNet head on public illustrations or a separate verified manifest."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from torch.nn import functional as F

from pill_recognition.models.dual_view import DualViewCNN, ENCODER, PILOT, ROOT, VERIFIED, digest, photo
from pill_recognition.scripts.prepare_dual_view import DATA, ROLES
from pill_recognition.training.pill_photos import prepare_pair
from pill_recognition.training.train_authenticity import LABELS, choose_threshold, read_manifest

SEED = 42
EPOCHS = 40


def pilot_data(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if len({r["example"] for r in rows}) != len(rows) or {r["source"] for r in rows} != set(ROLES):
        raise ValueError("Missing sources or repeated example")
    originals = {}
    for r in rows:
        role = ROLES[r["source"]]
        allowed = {"counterfeit"}
        if r["source"] == "study":
            allowed.add("presumed_authentic")
        if role == "agency":
            allowed.add("agency_authentic")
        if r["role"] != role or r["published_label"] not in allowed:
            raise ValueError("Unexpected source, role or label")
        for key in ("original_a", "original_b"):
            if originals.setdefault(r[key], role) != role:
                raise ValueError("Source image reused across splits")
    counts = Counter((r["role"], r["published_label"]) for r in rows)
    expected = {("train", "presumed_authentic"): 8, ("train", "counterfeit"): 10,
                ("agency", "agency_authentic"): 3, ("agency", "counterfeit"): 3,
                ("challenge", "counterfeit"): 3}
    if counts != expected:
        raise ValueError("Incomplete or changed publication benchmark")
    return ([(path.parent / r["view_a"], path.parent / r["view_b"]) for r in rows],
            np.array([int(r["published_label"] == "counterfeit") for r in rows]),
            np.array([r["role"] for r in rows]), rows)


def extract(model, pairs, path):
    fingerprint = hashlib.sha256(path.read_bytes())
    chunks, seen = [], set()
    with TemporaryDirectory() as folder:
        for start in range(0, len(pairs), 16):
            batch = []
            for a, b in pairs[start:start+16]:
                views = prepare_pair(a, b, folder, seen)
                for view in views:
                    fingerprint.update(bytes.fromhex(digest(view)))
                batch.append(torch.stack([photo(view) for view in views]))
            chunks.append(model.features(*torch.stack(batch).unbind(1)))
    return torch.cat(chunks), fingerprint.hexdigest()


def fit(model, x, y):
    if set(y.tolist()) != {0, 1} or not torch.isfinite(x).all():
        raise ValueError("Need both classes and finite training features")
    model.train()
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=0.003)
    weight = (y == 0).sum() / (y == 1).sum()
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(y)).split(32):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model.classify(x[idx]), y[idx].float(),
                                                       pos_weight=weight)
            loss.backward()
            optimizer.step()
    model.eval()


def metrics(y, scores, threshold):
    prediction = scores >= threshold
    tn, fp, fn, tp = map(int, confusion_matrix(y, prediction, labels=[0, 1]).ravel())
    result = dict(n=len(y), flagged=tp+fp, missed=fn, positive_recall=tp/(tp+fn))
    if tn+fp:
        result.update(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn+tp)/len(y),
                      specificity=tn/(tn+fp), macro_f1=float(f1_score(y, prediction, average="macro")),
                      roc_auc=float(roc_auc_score(y, scores)))
    return result


def train(manifest=None, encoder_path=ENCODER):
    torch.manual_seed(SEED)
    if manifest is None:
        path = DATA / "pairs.csv"
        pairs, y, roles, rows = pilot_data(path)
        task = PILOT
    else:
        path = manifest
        frame = read_manifest(path)
        pairs = [(path.parent/r.front_path, path.parent/r.back_path) for r in frame.itertuples()]
        y, roles = frame.label.map(LABELS).to_numpy(), frame.split.to_numpy()
        task = VERIFIED

    model = DualViewCNN(encoder_path)
    x, dataset_hash = extract(model, pairs, path)
    mask = roles == "train"
    fit(model, x[mask], torch.tensor(y[mask]))
    with torch.no_grad():
        scores = model.classify(x).numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite logits")
    val = roles == "val"
    threshold = choose_threshold(y[val], scores[val]) if task == VERIFIED else 0.0
    metadata = dict(task=task, encoder_sha256=digest(encoder_path),
                    dataset_sha256=dataset_hash, threshold=threshold, seed=SEED, epochs=EPOCHS)
    report = dict(metadata)
    if task == PILOT:
        report["verified_accuracy"] = None
        report["training_labels"] = dict(Counter(r["published_label"] for r in rows if r["role"] == "train"))
        report["limitation"] = "Published examples only. No verified genuine specimens or phone test set."
        for role in ("agency", "challenge"):
            idx = roles == role
            results = metrics(y[idx], scores[idx], threshold)
            if "accuracy" in results:
                results["label_agreement"] = results.pop("accuracy")
            results["examples"] = [
                dict(example=r["example"], source=r["source"], product=r["product"],
                     label=r["published_label"], flagged=bool(s >= threshold))
                for r, s in zip(rows, scores) if r["role"] == role]
            report[role] = results
    else:
        for role in ("val", "test"):
            idx = roles == role
            report[role] = metrics(y[idx], scores[idx], threshold)
            report[role]["groups"] = int(frame.loc[idx, "group_id"].nunique())
    return dict(**metadata, head=model.head.state_dict()), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="Published images only")
    mode.add_argument("--manifest", type=Path, help="Independently verified samples")
    args = parser.parse_args()
    torch.set_num_threads(2)
    state, report = train(args.manifest)
    name = "dual_view_pilot" if args.pilot else "dual_view_verified"
    checkpoint = ROOT / "weights" / (name + ".pth")
    output = (ROOT / "evaluation/screening/dual_view/pilot.json" if args.pilot
              else checkpoint.with_suffix(".json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2, allow_nan=False)
    torch.save(state, checkpoint)
    output.write_text(content + "\n")
    print(content)
    print(f"Saved {checkpoint}")


if __name__ == "__main__":
    main()
