"""Offline regression checks for the guided screening policy."""

import json
import unittest

from screening.guidance.artwork import INVENTORY, OUT, normalize, panel, read
from screening.guidance.fit import CHOICES, SELECTED, combine, decide, fit, metrics, run
from screening.guidance.reader import evidence, gtin10, identifiers, resolve

CODE = "00074-5182-19"
FACT = dict(
    top=CODE,
    ndc=[CODE],
    barcode=[CODE],
    score=0.9,
    gap=0.2,
    dose="agree",
    name=True,
    labeler=True,
    split="val",
)
CUTS = {"supplied": 0.53, "automatic": 0.45}


class GuidanceTests(unittest.TestCase):
    def test_unambiguous_panel(self):
        self.assertEqual(normalize("0074-5182-19"), CODE)
        self.assertEqual(normalize("12345-123-10"), "12345-0123-10")
        self.assertEqual(normalize("12345-1234-1"), "12345-1234-01")
        self.assertIsNone(normalize("0074518219"))
        xml = '<section><code code="51945-4"/><text>NDC 0074-5182-19 <reference value="a.jpg"/></text></section>'
        self.assertEqual(panel(xml, CODE), "a.jpg")
        self.assertIsNone(panel(xml.replace("NDC", "0074-5182-20 NDC"), CODE))
        self.assertIsNone(panel(xml.replace("51945-4", "other"), CODE))

    def test_barcode_and_print(self):
        self.assertEqual(gtin10("0300745182192"), "0074518219")
        self.assertIsNone(gtin10("0300745182191"))
        self.assertIsNone(gtin10("00000000000000"))
        raw = dict(text=["NDC 0074-5182-19"], codes=["0300745182192"])
        self.assertEqual(identifiers(raw, [dict(query="0074-5182-19", ndc=CODE)]), ({CODE}, {CODE}))
        self.assertEqual(identifiers(dict(text=["LOT 0074-5182-19"]), []), (set(), set()))

    def test_ambiguity_and_contradictions(self):
        for policy in CHOICES:
            self.assertEqual(resolve(FACT, policy), "resolved")
            for change in (
                dict(ndc=[], barcode=[]),
                dict(gap=0),
                dict(score=0.1),
                dict(ndc=["other"]),
                dict(barcode=["other"]),
                dict(dose="conflict"),
            ):
                self.assertNotEqual(resolve(dict(FACT, **change), policy), "resolved")
        self.assertEqual(resolve(dict(FACT, barcode=[]), "both"), "uncertain")

    def test_dose_and_unknown_artwork(self):
        row = dict(ndc=CODE, query="0074-5182-19", names=["Sample 10 MG"], labelers=["Maker"])
        facts = evidence(
            dict(text=["Sample 100 mg NDC 0074-5182-19"]), [row, dict(row, ndc="X")], [0.9, 0.2]
        )
        self.assertEqual(resolve(facts, "either"), "conflict")
        self.assertEqual(
            decide(dict(observed=""), FACT, dict(policy="either"))["decision"], "inconclusive"
        )
        with self.assertRaises(ValueError):
            combine(float("nan"), 0.9, 0.2, CUTS)

    def test_no_truth_in_decision(self):
        model = dict(policy="either", weight=0.6, cuts=CUTS, threshold=0.0)
        data = dict(automatic=0.2, supplied=0.85, observed="known")
        a = decide(data, FACT, model)
        b = decide(dict(data, condition="matched", front_product="other"), FACT, model)
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            fit([dict(package="X")], {"X": dict(FACT, split="test")}, CUTS)

    def test_selection_and_replay(self):
        facts = json.loads((OUT / "evidence.json").read_text())
        chosen = json.loads(SELECTED.read_text())
        results = json.loads((OUT / "results.json").read_text())
        rows = read(OUT / "val_inputs.csv")
        best, trials = fit(rows, facts, chosen["cuts"])
        self.assertEqual(trials, json.loads((OUT / "trials.json").read_text()))
        self.assertEqual(len({(t["policy"], t["weight"]) for t in trials}), 20)
        self.assertEqual(best["trial"], chosen["trial"])
        for t in trials:
            m = t["validation"]["matched"]
            self.assertLessEqual(m["flags"], 0.05 * m["resolved"])
        for name in ("val", "test"):
            inputs = read(OUT / (name + "_inputs.csv"))
            self.assertTrue(all(facts[r["package"]]["split"] == name for r in inputs))
            self.assertEqual(metrics(run(inputs, facts, chosen)), results[name]["conditions"])

    def test_separate_artwork_and_wrong_label_controls(self):
        found = [r for r in read(INVENTORY) if r["status"] == "found"]
        self.assertEqual(len(found), len({r["sha256"] for r in found}))
        self.assertEqual(len(found), len({r["ndc"] for r in found}))
        for name in ("val", "test"):
            rows = read(OUT / (name + ".csv"))
            matched = {r["index"]: r for r in rows if r["condition"] == "matched"}
            for r in rows:
                if r["condition"] == "wrong_package":
                    self.assertNotEqual(r["package"], matched[r["index"]]["package"])
                    self.assertEqual(r["automatic"], matched[r["index"]]["automatic"])

    def test_accurate_reader_reuses_frozen_decision(self):
        folder = OUT / "accurate"
        selected = json.loads(SELECTED.read_text())
        facts = json.loads((folder / "evidence.json").read_text())
        metrics_report = json.loads((folder / "results.json").read_text())
        for name in ("val", "test"):
            inputs = read(folder / (name + "_inputs.csv"))
            base = read(OUT / (name + "_inputs.csv"))
            keys = ("package", "index", "condition", "front_product", "automatic")
            self.assertEqual(
                [[r[k] for k in keys] for r in base], [[r[k] for k in keys] for r in inputs]
            )
            self.assertEqual(
                metrics(run(inputs, facts, selected)), metrics_report[name]["conditions"]
            )

    def test_scenarios_do_not_count_missing_claims_as_negatives(self):
        for folder in [OUT, OUT / "accurate"]:
            rows = read(folder / "published_scenarios.csv")
            self.assertEqual(len({r["example"] for r in rows}), 21)
            self.assertEqual(len({(r["example"], r["scenario"]) for r in rows}), 49)
            for r in rows:
                self.assertEqual(bool(r["flag"]), r["status"] == "resolved")
