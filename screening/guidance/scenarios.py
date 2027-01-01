"""Counterfactual strength checks, never paired counterfeit accuracy."""

import json
from collections import Counter
from tempfile import TemporaryDirectory

from pill_recognition.scripts import screen_product
from pill_recognition.scripts.evaluate_product_references import REPORT, claims, views
from pill_recognition.scripts.prepare_mixed_view import audit
from screening.guidance.artwork import INVENTORY, OUT, read, write
from screening.guidance.reader import resolve
from screening.guidance.screen import load, rx_reference, setup


def main(folder=OUT):
    setup()
    bank = screen_product.gallery_data()
    verifier, profile = screen_product.load(bank)
    policy = load()["policy"]
    originals = read(REPORT / "combined.csv")
    checked = [r.copy() for r in originals]
    audit(checked)
    if originals != checked:
        raise ValueError("Published image mismatch")
    rows = {r["ndc"]: r for r in read(INVENTORY) if r["status"] == "found"}
    evidence = json.loads((folder / "evidence.json").read_text())
    output = []
    jobs = []
    active = []
    refs = {}
    with TemporaryDirectory() as tmp:
        for r in originals:
            if r["source"] not in {"ortiz", "green"}:
                continue
            for code in claims(r):
                rec = dict(
                    example=r["example"],
                    label=r["published_label"],
                    product=r["product"],
                    scenario=code,
                    observed="",
                    status="unavailable",
                    score="",
                    flag="",
                )
                output.append(rec)
                if code not in evidence:
                    continue
                fact = evidence[code]
                status = resolve(fact, policy)
                rec.update(observed=fact["top"], status=status)
                if status != "resolved":
                    continue
                actual = fact["top"]
                key = rows[actual]["pill_id"]
                if not key:
                    key = actual
                    if key not in refs:
                        refs[key] = rx_reference(key, tmp)
                jobs.append((views(r), [key]))
                active.append(rec)
        if jobs:
            paths = [p for group, _ in jobs for p in group]
            scores = screen_product.supplied(paths, jobs, bank, profile, verifier, external=refs)
            for r, res in zip(active, scores, strict=True):
                r.update(score=res["score"], flag=int(res["flagged"]))
    write(folder / "published_scenarios.csv", output)
    print(Counter((r["product"], r["label"], r["status"], r["flag"]) for r in output))


if __name__ == "__main__":
    main()
