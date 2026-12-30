"""Surface extraction and reported results without network or local checkpoints."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from pill_recognition.models.surface import (
    CHANNELS, HAND, MARKS, describe, distances, interior, perturb,
)
from pill_recognition.models.surface_screen import predict
from pill_recognition.scripts.screen_surface import load_model
from pill_recognition.training.surface_data import MODEL, OUT, digest
from pill_recognition.training.train_surface import candidates, fit_head, utility


class SurfaceTests(unittest.TestCase):
    def test_crop_ignores_outer_frame(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"crop.png"
            x = np.full((224,224,3),130,np.uint8)
            cv2.imwrite(str(p),x)
            expected = interior(p)
            x[:16] = 35
            x[:,-16:] = 238
            cv2.imwrite(str(p),x)
            np.testing.assert_array_equal(interior(p),expected)
            cv2.imwrite(str(p),x*0)
            with self.assertRaises(ValueError):
                interior(p)

    def test_mark_probes_are_reproducible(self):
        tile = np.full((96,128,3),128.,np.float32)
        baseline = describe(tile)
        self.assertEqual(len(baseline),HAND)
        for kind in MARKS:
            changed = perturb(tile,kind,21)
            np.testing.assert_array_equal(changed,perturb(tile,kind,21))
            self.assertGreater(np.linalg.norm(describe(changed)-baseline),0)
            self.assertTrue(np.isfinite(describe(changed)).all())
        np.testing.assert_array_equal(tile,128.)
        with self.assertRaises(ValueError):
            perturb(tile,"bad",0)

    def test_capsule_orientation_and_symmetry(self):
        rng = np.random.default_rng(32)
        x,y = rng.normal(size=(2,3,HAND+4*sum(CHANNELS)))
        np.testing.assert_allclose(distances(x,y),distances(y,x))
        z = x.copy()
        z[:,:12] = x[:,:12].reshape(3,2,6)[:,::-1].reshape(3,12)
        np.testing.assert_allclose(distances(x,z),0.,atol=1e-8)

    def test_head_excludes_unused_features(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(40,12))
        head = fit_head(x,np.arange(40)>20,slice(2,6))
        self.assertEqual(np.count_nonzero(head["coef"][:2]+head["coef"][6:]),0)

    def test_decision_independent_of_order_and_labels(self):
        model = load_model(MODEL)
        rng = np.random.default_rng(11)
        q,ref = rng.normal(size=(2,3,2,HAND+4*sum(CHANNELS)))
        rows = [dict(identified="A",ambiguous_id=0,flagged=0,anomaly_score=.4) for _ in q]
        data = SimpleNamespace(query=q,ref=ref,rows=rows)
        first,flags,scores = predict(data,model)
        for row in rows:
            row.update(label="counterfeit",front_product="X")
        data.query=q[:,::-1]
        other,rev_flags,rev_scores = predict(data,model)
        np.testing.assert_allclose(rev_scores,scores)
        np.testing.assert_array_equal(rev_flags,flags)
        self.assertEqual(first[0]["front_mark_score"],other[0]["back_mark_score"])
        data.ref=ref[:,::-1]
        np.testing.assert_allclose(predict(data,model)[2],scores)
        data.ref=ref*np.nan
        with self.assertRaises(ValueError):
            predict(data,model)

    def test_history_and_reports(self):
        history = json.loads((OUT/"iterations.json").read_text())
        self.assertLessEqual(len(history),len(list(candidates())))
        self.assertLessEqual(len(list(candidates())),20)
        model = load_model(MODEL)
        best = max((r for r in history if r["threshold"] is not None),key=utility)
        self.assertEqual(model["iteration"],best["iteration"])
        for split in ("val","test","published"):
            report = json.loads((OUT/f"{split}.json").read_text())
            self.assertEqual(report["model_sha256"],digest(MODEL))
            if split=="published":
                rows = report["examples"]
            else:
                with (OUT/f"{split}.csv").open() as f:
                    rows = list(csv.DictReader(f))
            for row in rows:
                self.assertEqual(int(row["flagged"]),float(row["anomaly_score"])>=model["threshold"])

    def test_incompatible_checkpoint(self):
        model = load_model(MODEL)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"invalid.json"
            for key,val in (("imprint_sha256","changed"),("mark_threshold",2)):
                path.write_text(json.dumps({**model,key:val}))
                with self.assertRaises(ValueError):
                    load_model(path)
