"""Build region-level paired controls and frozen ResNet comparison features."""

import csv
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from package_analysis.models.print_regions import extract, feature_row, numeric
from package_analysis.training.pack_features import encoder
from package_analysis.training.print_audit.annotations import WORK, catalog
from package_analysis.training.print_audit.challenges import examples


def regions():
    specs = catalog()
    with (WORK / "alignments.csv").open() as f:
        rows = list(csv.DictReader(f))
    keys = defaultdict(set)
    for row in rows:
        keys[row["split"]].add(row["product"])
    for row in rows:
        if not int(row["aligned"]):
            continue
        source, key = row["source"], row["product"]
        spec = specs[source][key]
        with np.load(WORK / (row["uid"] + ".npz")) as f:
            result = (f["warp"], f["support"], f["H"])
        for kind in spec["regions"]:
            pair = extract(result, source, key, spec, kind)
            if pair is None:
                continue
            ref, im, _ = pair
            metadata = dict(row, kind=kind, expected=spec["number"] if kind == "dosage" else "")
            yield (
                dict(metadata, case="original", action="none", target=metadata["expected"]),
                ref,
                im,
            )
            if row["split"] == "natural":
                continue
            edited = examples(row, kind, ref, im, specs[source], keys[row["split"]])
            if edited is None:
                continue
            control, altered, action, new = edited
            yield (
                dict(metadata, case="control", action=action, target=metadata["expected"]),
                ref,
                control,
            )
            yield dict(metadata, case="altered", action=action, target=new or ""), ref, altered


@torch.inference_mode()
def cnn_pairs(images, net, device):
    """Spatial and pooled agreement at three scales of the existing packaging encoder."""
    values = []
    for i in range(0, len(images), 48):
        batch = images[i : i + 48]
        x = np.stack(
            [
                cv2.resize(im, (160, 80), interpolation=cv2.INTER_AREA)
                for pair in batch
                for im in pair
            ]
        )
        x = torch.from_numpy(x[:, :, :, ::-1].copy()).float().permute(0, 3, 1, 2) / 255
        x = (x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        x = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x.to(device))))))
        stats = []
        for layer in (net.layer2, net.layer3, net.layer4):
            x = layer(x)
            a, b = x[::2], x[1::2]
            local = F.cosine_similarity(a, b, dim=1).flatten(1)
            stats.extend(
                [
                    local.mean(1),
                    local.min(1).values,
                    local.std(1),
                    F.cosine_similarity(a.mean((2, 3)), b.mean((2, 3))),
                ]
            )
        values.append(torch.stack(stats, 1).cpu().numpy())
    return np.concatenate(values)


def features(rows, images, net, device):
    numeric_and_visual = []
    for row, (ref, im) in zip(rows, images):
        ocr = numeric(im) if row["kind"] == "dosage" else ("", 0.0)
        row.update(read=ocr[0], confidence=ocr[1])
        numeric_and_visual.append(feature_row(ref, im, row["kind"], row["expected"], ocr))
    deep = cnn_pairs(images, net, device)
    return np.column_stack([np.float32(numeric_and_visual), deep])


def build():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    net, device = encoder()
    rows, images = [], []
    for row, ref, im in regions():
        rows.append(row)
        images.append((ref, im))
    print(len(rows), "regions", flush=True)
    chunks = []
    for i in range(0, len(rows), 240):
        chunks.append(features(rows[i : i + 240], images[i : i + 240], net, device))
        print(i, len(rows), flush=True)
    x = np.concatenate(chunks)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature")
    np.save(WORK / "features.npy", x)
    with (WORK / "examples.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    build()
