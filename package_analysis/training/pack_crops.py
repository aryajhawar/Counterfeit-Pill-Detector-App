"""Rectify both datasets and run local optical recognition on the isolated crops."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2

from package_analysis.models.boundary import cutout
from package_analysis.training.pack_data import CACHE, OUT, manifest


def crop(source):
    weights = json.loads((OUT / "boundary.json").read_text())["weights"]
    target = CACHE / source
    cv2.setNumThreads(1)

    def process(r):
        uid = r["uid"]
        im = cv2.imread(str(target / (uid + ".jpg")))
        cropped, mask, ok = cutout(im, weights)
        if not cv2.imwrite(
            str(target / (uid + "_crop.jpg")), cropped, [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            raise OSError(uid)
        cv2.imwrite(str(target / (uid + "_mask.png")), mask)
        return uid, ok

    with ThreadPoolExecutor(4) as pool:
        info = dict(pool.map(process, manifest(source)))
    (target / "geometry.json").write_text(json.dumps(info))
    print(source, sum(info.values()), len(info), flush=True)


def ocr(source):
    target = CACHE / source
    dest = target / "text.jsonl"
    done = set()
    if dest.exists():
        done = {json.loads(line)["uid"] for line in dest.read_text().splitlines()}
    with (
        subprocess.Popen(
            [CACHE / "read_all"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        ) as reader,
        dest.open("a") as f,
    ):
        for i, row in enumerate(manifest(source)):
            uid = row["uid"]
            if uid in done:
                continue
            print(target / (uid + "_crop.jpg"), file=reader.stdin, flush=True)
            result = json.loads(reader.stdout.readline())
            print(json.dumps(dict(uid=uid, **result)), file=f, flush=True)
            if i % 50 == 0:
                print(i, result["text"][:2], flush=True)
        reader.stdin.close()


if __name__ == "__main__":
    for operation in sys.argv[2:]:
        {"crop": crop, "ocr": ocr}[operation](sys.argv[1])
