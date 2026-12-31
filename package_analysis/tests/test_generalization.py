import csv
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np

from package_analysis.models.pack_interior import (
    aligned,
    foreground,
    interior,
    keypoints,
)
from package_analysis.models.pack_match import (
    LocalIndex,
    aggregate,
    consensus,
    shortlist,
)
from package_analysis.scripts.verify_interior import verify
from package_analysis.training.generalization.compare import paired, predictions
from package_analysis.training.generalization.data import REPORT
from package_analysis.training.generalization.train import (
    Enrolled,
    configurations,
    partition,
)
from package_analysis.training.pack_data import OUT


class InteriorTests(unittest.TestCase):
    def test_border_change_does_not_reach_features(self):
        rng = np.random.default_rng(4)
        x = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
        y = np.full_like(x, 17)
        y[10:-10, 10:-10] = x[10:-10, 10:-10]
        np.testing.assert_array_equal(interior(x), interior(y))
        with self.assertRaises(ValueError):
            interior(x[:50])

    def test_mask_and_empty_keypoints(self):
        tokens = np.zeros((18, 18, 2), np.float32)
        tokens[:, :, 0] = 1
        tokens[4:14, 4:14] = [0, 1]
        im = np.full((144, 180, 3), 127, np.uint8)
        mask = foreground(tokens, im.shape)
        self.assertTrue(mask[70, 80])
        self.assertFalse(mask[0, 0])
        self.assertEqual(aligned(im, mask).shape, (320, 320, 3))
        points = keypoints(im, mask)
        self.assertEqual(len(points[1]), 0)
        np.testing.assert_array_equal(LocalIndex([points], "cpu").match(points, [0]), [0])

    def test_consensus_requires_independent_strokes(self):
        xy = np.float32([[50 * (i % 4), 40 * (i // 4), 2, 0] for i in range(12)])
        other = xy + np.float32([35, 25, 0, 0])
        matches = np.float32([[0.99, 0.55, i] for i in range(len(xy))])
        self.assertGreater(consensus(xy, other, matches), 5)
        matches[:, 2] = 0
        self.assertEqual(consensus(xy, other, matches), 0)

    def test_unequal_enrollment(self):
        labels = np.array(["a", "b", "b", "b", "b", "c"])
        products = np.unique(labels)
        score = np.array([[0.4, 0.2, 0.1, 0.3, 0.7, 0.6]])
        keep = shortlist(score, labels, products)[0]
        self.assertEqual(set(labels[keep]), set(products))
        self.assertEqual(len(set(keep)), 5)
        np.testing.assert_allclose(aggregate(score, labels, products, 1), [[0.4, 0.5, 0.6]])

    def test_reference_only(self):
        row = dict(role="query", uid="one", product="A", split="external")
        with self.assertRaises(ValueError):
            Enrolled([row])
        with patch(
            "package_analysis.training.generalization.train.rows_for",
            return_value=[row, dict(row, role="ref")],
        ):
            with self.assertRaises(ValueError):
                partition("pharmassist", "external")

    def test_unknown_and_blank_are_inconclusive(self):
        with patch(
            "package_analysis.scripts.verify_interior.rows_for",
            return_value=[dict(role="ref", product="A")],
        ):
            for claim in ["A", "absent"]:
                result = verify(np.zeros((100, 100, 3), np.uint8), claim)
                self.assertEqual(result["result"], "Inconclusive")
                self.assertEqual(result["authenticity"], "undetermined")

    def test_enrollment_is_disjoint(self):
        with (OUT / "manifest.csv").open() as stream:
            baseline = {r["uid"] for r in csv.DictReader(stream)}
        with (REPORT / "extra.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1520)
        self.assertTrue(all(r["role"] == "ref" for r in rows))
        self.assertEqual(len({r["uid"] for r in rows} - baseline), len(rows))

    def test_original_and_expanded_queries(self):
        digest = hashlib.sha256((REPORT / "selected.npz").read_bytes()).hexdigest()
        base = predictions(OUT / "external_predictions.csv")
        summaries = json.loads((REPORT / "paired.json").read_text())
        for name in ("pharmassist", "expanded"):
            rows = predictions(REPORT / (name + "_predictions.csv"))
            summary = json.loads((REPORT / (name + ".json")).read_text())
            self.assertEqual(summary["model_sha256"], digest)
            self.assertEqual(len(rows), summary["n"])
            self.assertEqual(
                sum(r["product"] == r["predicted"] for r in rows.values()), summary["correct"]
            )
            counts = paired(base, rows)
            for k in ("lost", "fixed", "both_wrong"):
                self.assertEqual(counts[k], summaries[name][k])
            self.assertTrue(all(r["wrong_claim"] != r["product"] for r in rows.values()))
            self.assertEqual(sum(summary["matched"].values()), len(base))
            self.assertEqual(sum(summary["mismatched"].values()), len(base))

    def test_probes_use_same_inputs_and_class_counts(self):
        probes = json.loads((REPORT / "border_probes.json").read_text())
        for source in ("mobile", "pharmassist", "expanded"):
            metrics = json.loads((REPORT / (source + ".json")).read_text())
            if source != "expanded":
                border = metrics["border"]
                self.assertEqual(border["identical_after_random_rim"], border["checked"])
                self.assertAlmostEqual(
                    probes[source]["raw"]["balanced"], border["raw_original_pairs"]
                )
            for stage in probes[source].values():
                self.assertEqual(stage["queries"], metrics["n"])
                calculated = 0.5 + (stage["accepted_matches"] - stage["accepted_wrong"]) / (
                    2 * stage["queries"]
                )
                self.assertAlmostEqual(calculated, stage["balanced"])

    def test_selection_matches_validation(self):
        trials = json.loads((REPORT / "validation.json").read_text())
        self.assertEqual(len(trials), 20)
        self.assertEqual(len(list(configurations())), 20)

        def key(r):
            a, b = r["clean"], r["stress"]
            return (
                min(a["top1"], b["top1"]),
                a["top1"] + b["top1"],
                a["balanced"] + b["balanced"],
                r["margin_p10"],
            )

        selected = max(trials, key=key)
        with np.load(REPORT / "selected.npz") as model:
            self.assertEqual(int(model["iteration"]), selected["iteration"])
            self.assertEqual(float(model["threshold"]), selected["threshold"])
            self.assertEqual(model["projection"].shape, (selected["width"], 512))
