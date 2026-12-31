"""Check the existing local scans against the 2002 Shootout before attaching assay targets."""

import io
import json
import zipfile

import numpy as np
from scipy.io import loadmat
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score

from .sources import LOCAL, RAW, REPORT, verify


def match_tablets(local, public):
    if local.shape != public.shape or not np.allclose(local, public, atol=5.01e-6, rtol=0):
        raise ValueError("Local tablet scans do not match the archive in order and precision")
    return float(np.abs(local - public).max())


def main():
    verify()
    with zipfile.ZipFile(RAW / "shootout.zip") as archive:
        study = loadmat(io.BytesIO(archive.read("nir_shootout_2002.mat")), simplify_cells=True)

    def partition(key):
        data = study[key + "_1"]
        target = study[key + "_Y"]
        if str(target["label"][1, 0][2]).strip() != "assay" or not np.array_equal(
            data["axisscale"][1, 0], np.arange(600, 1900, 2)
        ):
            raise ValueError("Unexpected Shootout schema")
        return data["data"], target["data"][:, 2]

    x, y = partition("calibrate")
    model = PLSRegression(n_components=8).fit(x, y)
    report = {"calibration_n": len(y), "components": 8}
    for key in ["validate", "test"]:
        scans, actual = partition(key)
        path = LOCAL / "tablet-spectra.csv"
        if key == "test" and path.exists():
            local = np.loadtxt(path, delimiter=",", usecols=range(1, 651))
            report["max_local_rounding_error"] = match_tablets(local, scans)
            scans = local
        pred = model.predict(scans).ravel()
        report[key] = dict(
            n=len(actual),
            mae=float(np.abs(pred - actual).mean()),
            rmse=float(np.sqrt(np.mean((pred - actual) ** 2))),
            r2=float(r2_score(actual, pred)),
            mean_baseline_mae=float(np.abs(y.mean() - actual).mean()),
        )
    REPORT.mkdir(exist_ok=True)
    (REPORT / "tablets.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    # Single unlabelled scene. Summarize channels without generating training labels.
    vis = LOCAL / "imec_vis.zip"
    if vis.exists():
        with zipfile.ZipFile(vis) as archive:
            header = archive.read("pills.hdr").decode()
            bands = np.fromstring(header.split("wavelength = {")[1].split("}")[0], sep=",")
            image = np.frombuffer(archive.read("pills.raw"), dtype="<f4").reshape(1080, 2040, 16)
        quantiles = np.nanpercentile(image, [5, 50, 95], axis=(0, 1))
        np.savetxt(
            REPORT / "vis_scene.csv",
            np.column_stack([bands, quantiles.T]),
            fmt="%.7g",
            delimiter=",",
            header="wavelength_nm,p05,median,p95",
            comments="",
        )


if __name__ == "__main__":
    main()
