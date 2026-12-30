"""Test candidate selection, data separation and screening without patient data."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pill_recognition.models.pair_anomaly import (
    VERSION, combine, components, normalize, pair_features, research_label,
)
from pill_recognition.scripts import screen_anomaly
from pill_recognition.training import anomaly_data as data
from pill_recognition.training import train_anomaly as train


class AnomalyTests(unittest.TestCase):
    def test_controls_preserve_marginals(self):
        ids = np.repeat(np.arange(5), 2)
        q = np.random.default_rng(0).normal(size=(len(ids), 2, 512))
        random, hard = data.partners(ids, q)
        for idx in (random, hard):
            self.assertTrue(np.all(ids != ids[idx]))
            np.testing.assert_array_equal(np.sort(idx), np.arange(len(ids)))
        sim = q[:,0] @ q[:,0].T
        self.assertGreaterEqual(sim[np.arange(len(ids)),hard].sum(),
                                sim[np.arange(len(ids)),random].sum())

    def test_shortcuts_exclude_center(self):
        with TemporaryDirectory() as folder:
            paths = [Path(folder)/f"{i}.png" for i in range(4)]
            for i, path in enumerate(paths):
                image = np.full((32,32), 50*(i//2), np.uint8)
                image[8:-8,8:-8] = (i % 2)*255
                cv2.imwrite(str(path), image)
            a, b, c, d = paths
            pairs = np.array([(a,b),(c,d),(a,d),(c,b),(a,d),(c,b)])
            audit = train.shortcut_audit(pairs, np.arange(6)>=2)
            self.assertEqual(audit["auc"]["border_brightness_difference"], 1.)
            self.assertIsNone(audit["common_bins"])

    def test_balancing_removes_shortcut_with_shared_bins(self):
        feature = np.array([0,0,0,1, 0,1,1,1, 0,1,1,1])
        flags = feature > 0
        self.assertEqual(train.performance(flags)["balanced_accuracy"], .75)
        balanced = train.balanced_bins(np.column_stack([feature,feature]), flags)
        self.assertEqual(balanced["common_count_per_group"], 2)
        self.assertEqual(balanced["balanced_accuracy"], .5)

    def test_split_leakage(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(data, "DATA", root), patch.object(data, "ROOT", root):
                for split in ("train","val","test"):
                    for side in ("a","b"):
                        (root/(split+side)).write_text(split+side)
                    with (root/f"{split}_pairs.csv").open("w") as stream:
                        writer = csv.writer(stream)
                        writer.writerow(["pilltype_id","front_path","back_path"])
                        writer.writerow([split, split+"a", split+"b"])
                data.check_splits()
                (root/"testb").write_text("traina")
                with self.assertRaisesRegex(ValueError,"photograph"):
                    data.check_splits()

    def test_feature_symmetry_and_dimensions(self):
        rng = np.random.default_rng(101)
        a = rng.uniform(size=(4,2,9))
        q = rng.normal(size=(4,2,896))
        g = rng.normal(size=(12,2,896))
        features = pair_features(a,q,g)
        self.assertEqual(features.shape, (4,21))
        np.testing.assert_allclose(features,pair_features(a[:,::-1],q[:,::-1],g[:,::-1]))
        with self.assertRaises(ValueError):
            pair_features(a,q*np.nan,g)

    def test_budget_and_threshold(self):
        self.assertLessEqual(len(list(train.candidates())),20)
        # A tempting lower threshold violates the false-positive limit.
        scores = np.r_[np.zeros(8), .65, .7, np.full(15,.6), np.full(5,.8)]
        t = train.cutoff(scores)
        self.assertEqual(t,.8)
        result = train.performance(scores >= t, scores)
        self.assertEqual(result["false_flags"],0)
        self.assertEqual(result["balanced_accuracy"],.625)

    def test_numeric_export(self):
        x = np.random.default_rng(13).uniform(size=(90,21))
        state = train.fit(x)
        gap = np.full(len(x),.2)
        raw = components(state,x,gap,gap)
        copy = components(json.loads(json.dumps(state)),x,gap,gap)
        scales = {k:[0.,1.] for k in raw}
        for params in train.candidates():
            np.testing.assert_allclose(combine(normalize(raw,scales),params),
                                       combine(normalize(copy,scales),params))
        with self.assertRaises(ValueError):
            components(state,x,gap,-gap)

    def test_ambiguous_id_cannot_clear(self):
        self.assertEqual(research_label(False, True),"inconclusive")
        self.assertEqual(research_label(False, False),"real_looking")
        self.assertEqual(research_label(True, False),"counterfeit_suspected")

    def test_wrong_weights(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"model.json"
            path.write_text(json.dumps(dict(version=VERSION, depends={})))
            with patch.object(screen_anomaly, "dependencies", return_value={"encoder":"changed"}):
                with self.assertRaisesRegex(ValueError,"do not match"):
                    screen_anomaly.load_model(path)
