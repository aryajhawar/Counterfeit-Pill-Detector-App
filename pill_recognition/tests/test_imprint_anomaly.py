"""Tests for order symmetry, scoring, candidate restrictions and model selection."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from pill_recognition.models.imprint_anomaly import (
    WIDTH, ocr_evidence, ocr_windows, shortlist, stroke_evidence,
)
from pill_recognition.models.imprint_screen import evidence, fuse, predict
from pill_recognition.scripts.screen_imprint import load_model
from pill_recognition.training.imprint_data import MODEL, OUT, digest
from pill_recognition.training.train_imprint_anomaly import candidates, choose_threshold, fit


HEAD = dict(center=[0.], scale=[1.], coef=[1.], intercept=0.)


class ImprintTests(unittest.TestCase):
    def test_search_includes_visual_and_text_without_duplicates(self):
        rng = np.random.default_rng(7)
        gallery = np.eye(20, 512, dtype=np.float32)
        refs = rng.integers(0,255,size=(20,36,24,24),dtype=np.uint8)
        ids = shortlist(gallery[[15]], gallery, refs[[15],None].repeat(4,1), refs)
        self.assertEqual(ids.shape, (1,WIDTH))
        self.assertEqual(ids[0,0],15)
        self.assertEqual(len(set(ids[0])),WIDTH)

    def test_character_identity_conflict(self):
        maps = np.zeros((4,36,24,24), dtype=np.uint8)
        maps[0,3,9:12,9:12] = 255
        refs = np.zeros((2,8,8,36), dtype=np.float32)
        refs[0,3,3,3] = refs[1,3,3,5] = 1
        metrics = ocr_evidence(ocr_windows(maps), refs)
        self.assertGreater(metrics[0,0],metrics[1,0])
        self.assertLess(metrics[0,4],metrics[1,4])

    def test_missing_strokes(self):
        raw = np.zeros((2,16+4*24*24))
        raw[:,16+576:16+1152] = 1
        raw[0,16:16+576] = 1
        self.assertGreater(stroke_evidence(raw)[1,0], stroke_evidence(raw)[0,0])

    def test_assignment_and_exact_ties(self):
        alt = np.array([[[5,2],[3,0]],[[3,2],[4,1]]],dtype=float)[...,None]
        chosen = np.array([[[3,1],[1,2]],[[3,1],[4,2]]],dtype=float)[...,None]
        scores, paired, *_ = evidence(alt, chosen, HEAD)
        self.assertEqual(scores["drop"][0],2.)
        for a,c in ((alt[:,::-1],chosen[:,::-1]),(alt,chosen[:,:,::-1])):
            reversed_scores, *_ = evidence(a,c,HEAD)
            for k in scores:
                np.testing.assert_allclose(scores[k], reversed_scores[k])
        with self.assertRaises(ValueError):
            evidence(alt, chosen*np.nan, HEAD)

    def test_training_ignores_alternate_side_of_same_product(self):
        rng = np.random.default_rng(17)
        ids = np.tile(np.arange(WIDTH+2), (12,1))
        ids[:,-2:] = [0,1]
        x = rng.normal(size=(*ids.shape,36))
        _, counts = fit(ids,x, np.arange(12)%2)
        self.assertEqual(counts["competing_faces"],12*(WIDTH-2))

    def test_budget_and_constraints(self):
        self.assertLessEqual(len(list(candidates())),20)
        scores = np.array([.6,.2,.3, .9,.8,.7, .7,.4,.3])
        self.assertIsNone(choose_threshold(scores,0,4))
        cutoff = choose_threshold(scores,0,3)
        self.assertEqual((scores[:3]>=cutoff).sum(),0)
        self.assertEqual((scores[3:6]>=cutoff).sum(),3)

    def test_baseline_and_labels_do_not_enter_face_scores(self):
        params = dict(weights={"full_conflict":1},scales={"full_conflict":[1,1]},
                      heads={"full":HEAD},threshold=.5)
        row = dict(identified="X",anomaly_score=.02,flagged=0,ambiguous_id=1)
        data = SimpleNamespace(rows=[row],ids=np.array([[[0],[1]]]),gallery=np.array(["X"]),
                               alt=np.full((1,2,1,1),2.),chosen=np.full((1,2,2,1),2.))
        rows, *_ = predict(data,params)
        self.assertEqual(rows[0]["research_label"],"inconclusive")
        row.update(label="counterfeit",flagged=1)
        self.assertEqual(predict(data,params)[0][0]["research_label"],"inconclusive")
        data.alt[0,0] = 6
        self.assertEqual(predict(data,params)[0][0]["research_label"],"counterfeit_suspected")
        with self.assertRaises(ValueError):
            fuse({"full_conflict":np.array([np.nan])},params)

    def test_saved_scores_and_frozen_model_agree(self):
        model = load_model(MODEL)
        for name in ("val", "test", "published"):
            report = json.loads((OUT/f"{name}.json").read_text())
            self.assertEqual(report["model_sha256"], digest(MODEL))
            if name == "published":
                rows = report["examples"]
            else:
                with (OUT/f"{name}.csv").open() as f:
                    rows = list(csv.DictReader(f))
            for row in rows:
                self.assertEqual(float(row["anomaly_score"]) >= model["threshold"],
                                 bool(int(row["flagged"])))

    def test_reject_stale_base(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"model.json"
            path.write_text(json.dumps(dict(version="imprint_screen_v1",base_sha256="old")))
            with self.assertRaisesRegex(ValueError,"Incompatible"):
                load_model(path)
