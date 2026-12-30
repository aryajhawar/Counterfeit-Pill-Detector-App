"""Tests for grouped fitting, dynamic weights and consistent saved decisions."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.optimize import check_grad

from pill_recognition.models.adaptive import BRANCHES, features, predict
from pill_recognition.scripts.screen_adaptive import load_model
from pill_recognition.training.adaptive_data import MODEL, OUT, PRINT, SURFACE, digest, product_folds
from pill_recognition.training.train_adaptive import candidates, gate_objective, utility


class AdaptiveTests(unittest.TestCase):
    def test_excludes_both_sources(self):
        rows = [dict(front_product=str(i),back_product=str((i+d)%24))
                for d in (0,1,4) for i in range(24)]
        seen = set()
        def products(indices):
            return {v for i in indices for v in rows[i].values()}
        for train,held in product_folds(rows):
            self.assertTrue(products(train).isdisjoint(products(held)))
            seen.update(held)
        self.assertEqual(seen,set(range(len(rows))))

    def test_gate_gradient(self):
        rng = np.random.default_rng(11)
        args = (rng.normal(size=(12,4)),rng.normal(size=(12,3)),
                rng.integers(2,size=12),np.full(12,1/12),.1)
        error = check_grad(lambda p:gate_objective(p,*args)[0],
                           lambda p:gate_objective(p,*args)[1],rng.normal(size=13))
        self.assertLess(error,1e-6)

    def test_gate_is_adaptive(self):
        state = load_model(MODEL)["state"]
        raw = {k:np.array([v,v]) for k,v in zip(state["keys"],state["center"])}
        gate = np.asarray(state["gate"])
        i = np.argmax(np.ptp(gate,axis=1))
        raw[state["keys"][i]][0]+=state["scale"][i]
        scores,w = predict(raw,state)
        self.assertTrue(np.all((scores>=0)&(scores<=1)))
        np.testing.assert_allclose(w.sum(1),1.)
        self.assertFalse(np.allclose(w[0],w[1]))
        raw[state["keys"][0]][0]=np.nan
        with self.assertRaises(ValueError):
            predict(raw,state)

    def test_order_invariance_and_no_label_input(self):
        rng = np.random.default_rng(35)
        heads = json.loads((PRINT/"selected.json").read_text())["heads"]
        surface = json.loads((SURFACE/"selected.json").read_text())["heads"]
        imp = SimpleNamespace(rows=[dict(anomaly_score=.5) for _ in range(4)],
                              alt=rng.normal(size=(4,2,15,36)),chosen=rng.normal(size=(4,2,2,36)),
                              ids=rng.integers(0,500,size=(4,2,15)))
        surf = SimpleNamespace(rows=[dict(anomaly_score=.4,flagged=0) for _ in range(4)],
                               query=rng.normal(size=(4,2,1860)),ref=rng.normal(size=(4,2,1860)))
        pixels = rng.normal(size=(4,2,2))
        raw = features(imp,surf,heads,surface,np.ones(4),pixels)
        for row in imp.rows:
            row.update(label="counterfeit",identified="other",source="unrelated")
        imp.ids,imp.chosen,imp.alt = imp.ids[:,::-1],imp.chosen[:,::-1],imp.alt[:,::-1]
        surf.query = surf.query[:,::-1]
        rev = features(imp,surf,heads,surface,np.ones(4),pixels[:,::-1])
        for name in raw:
            np.testing.assert_allclose(raw[name],rev[name])

    def test_stale_weights_and_threshold(self):
        params = load_model(MODEL)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"state.json"
            for changes in (dict(depends={}),dict(threshold=0)):
                path.write_text(json.dumps({**params,**changes}))
                with self.assertRaises(ValueError):
                    load_model(path)

    def test_selection_and_reports(self):
        params = load_model(MODEL)
        history = json.loads((OUT/"iterations.json").read_text())
        self.assertLessEqual(len(history),len(list(candidates())))
        self.assertLessEqual(len(list(candidates())),20)
        winner = max((r for r in history if r["threshold"] is not None),key=utility)
        self.assertEqual(params["iteration"],winner["iteration"])
        self.assertLessEqual(winner["false_flags"],params["false_flag_limit"])
        for split in ("val","test","published"):
            report = json.loads((OUT/f"{split}.json").read_text())
            self.assertEqual(report["model_sha256"],digest(MODEL))
            if split=="published":
                rows = report["examples"]
            else:
                with (OUT/f"{split}.csv").open() as f:
                    rows = list(csv.DictReader(f))
            for row in rows:
                self.assertAlmostEqual(sum(float(row[k+"_weight"]) for k in BRANCHES),1.)
                self.assertEqual(int(row["flagged"]),float(row["anomaly_score"])>=params["threshold"])
