import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spectral_analysis.models import load_cnn
from spectral_analysis.sensor import (
    BANDS,
    NM,
    SETTINGS,
    calibrate,
    join_specimens,
    screen,
    train,
)
from spectral_analysis.tablets import match_tablets


def fixture():
    items = []
    for i, kind in enumerate(["dark", "white"] + ["sample"] * 5):
        row = dict.fromkeys(SETTINGS, "fixed")
        row.update(
            reading_id=str(i),
            reading_type=kind,
            sample_id="A" if i > 1 else "",
            session_id="day1",
            qc="pass",
            dark_id="0",
            white_id="1",
            scan_index=str(i - 1),
        )
        for j, band in enumerate(BANDS):
            row[band] = str(10 if i == 0 else 110 if i == 1 else 40 + j + i)
        items.append(row)
    return pd.DataFrame(items)


def prepare():
    meta = []
    features = []
    for k, split in enumerate(["train", "validation", "test"]):
        for j, product in enumerate("AB"):
            sid = f"{product}{k}"
            meta.append(
                dict(
                    sample_id=sid,
                    product_id=product,
                    package_id=sid,
                    lot_id=str(k),
                    group_id=sid,
                    split=split,
                )
            )
            features.append(
                dict(
                    sample_id=sid,
                    **dict(zip(BANDS, np.linspace(0.2, 0.4, 18) + 0.3 * j + 0.001 * k)),
                )
            )
    return pd.DataFrame(features), pd.DataFrame(meta)


class SpectralTests(unittest.TestCase):
    def test_reference_ratio(self):
        f = calibrate(fixture(), 20, 200, 0.1)
        self.assertEqual(list(f.sample_id), ["A"])
        self.assertAlmostEqual(f.nm_410[0], 0.34)
        self.assertAlmostEqual(f.nm_940[0], 0.51)
        self.assertAlmostEqual(f.sd_410[0], np.std(range(5), ddof=1) / 100)

    def test_reject_broken_scans(self):
        for idx, key, value in [
            (0, "gain", "bad"),
            (1, "session_id", "day2"),
            (1, BANDS[1], "20"),
            (2, "scan_index", "2"),
            (4, "dark_id", "1"),
            (3, "qc", "fail"),
            (3, "reading_id", "1"),
            (5, BANDS[0], "200"),
            (6, BANDS[0], "nan"),
            (5, BANDS[0], "99"),
            (4, "sample_id", ""),
        ]:
            with self.subTest(key=key, value=value):
                r = fixture()
                r.loc[idx, key] = value
                with self.assertRaises(ValueError):
                    calibrate(r, 20, 200, 0.1)
        for n in (0, 2, 6):
            with self.assertRaises(ValueError):
                calibrate(fixture().head(n), 20, 200, 0.1)

    def test_grouping(self):
        for field in ["group_id", "package_id", "lot_id", "sample_id"]:
            f, m = prepare()
            m.loc[2, field] = m.loc[0, field]
            with self.assertRaises(ValueError):
                join_specimens(f, m)

    def test_sensor_roundtrip(self):
        torch.set_num_threads(2)
        f, m = prepare()
        settings = dict.fromkeys(SETTINGS, "fixed")
        df = join_specimens(f, m).assign(**settings)
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(temp)
            train(df, path)
            report = json.loads((path / "evaluation.json").read_text())
            self.assertEqual(report["matched_n"], 2)
            self.assertEqual(set(report["test"]), {"svm", "mlp", "forest", "cnn"})
            with contextlib.redirect_stdout(io.StringIO()) as out:
                screen(f.tail(1), settings, path, "A")
            self.assertTrue(json.loads(out.getvalue())["review"])
            with self.assertRaises(ValueError):
                screen(f, settings, path, "unknown")
            with self.assertRaises(ValueError):
                screen(f, {}, path, "A")
            with self.assertRaises(ValueError):
                load_cnn(path / "sensor.npz", NM, "brand")
            with self.assertRaises(ValueError):
                load_cnn(path / "sensor.npz", NM[::-1], "AS7265x-reflectance")

    def test_archive_order(self):
        x = np.arange(8).reshape(2, 4)
        self.assertLess(match_tablets(x, x + 0.000005), 0.000006)
        with self.assertRaises(ValueError):
            match_tablets(x, x[::-1])

    def test_public_checkpoints(self):
        from spectral_analysis.sources import REPORT

        for task in ["brand", "mixture"]:
            path = REPORT / f"{task}.npz"
            with np.load(path, allow_pickle=False) as f:
                grid = json.loads(f["metadata"].item())["wavelengths"]
            self.assertEqual(len(grid), 228)
            self.assertTrue(np.all(np.diff(grid) > 0))
            with self.assertRaises(ValueError):
                load_cnn(path, NM, task)
            model, _ = load_cnn(path, grid, task)
            with self.assertRaises(ValueError):
                model.predict(np.zeros((1, 228)))
