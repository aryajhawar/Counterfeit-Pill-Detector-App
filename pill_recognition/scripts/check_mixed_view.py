"""Replay pilot scores and evaluate the later Khuluza pairs without refitting."""

import torch

from pill_recognition.models.mixed_view import ROOT, WEIGHTS, digest, screen
from pill_recognition.scripts.prepare_mixed_view import (
    INVENTORY,
    REPORT,
    audit,
    read_rows,
    write_rows,
)


def main():
    torch.set_num_threads(2)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if state["inventory_sha256"] != digest(INVENTORY):
        raise ValueError("Pilot inventory has changed")
    combined = read_rows(REPORT / "combined.csv")
    original = read_rows(INVENTORY)
    if combined[: len(original)] != original:
        raise ValueError("Inconsistent inventories")
    checked = [r.copy() for r in combined]
    audit(checked)
    if checked != combined:
        raise ValueError("Unexpected image content")
    entries = {r["example"]: r for r in combined}

    def paths(r):
        return [ROOT / r[k] for k in ("view_a", "view_b") if r[k]]

    for pred in read_rows(REPORT / "predictions.csv"):
        r = entries[pred["example"]]
        replay = screen(paths(r))
        if abs(replay["logit"] - float(pred["logit"])) > 1e-4 or int(
            replay["publication_flag"]
        ) != int(pred["flag"]):
            raise ValueError(f"Replay failed for {r['example']}")
    results = []
    for r in combined[len(original) :]:
        if r["role"] != "late_check" or r["source"] != "khuluza":
            raise ValueError("Unrecognized late example")
        pair = paths(r)
        a, b = (screen([p])["logit"] for p in pair)
        score = screen(pair)["logit"]
        if abs(score - (a + b) / 2) > 1e-4:
            raise ValueError("Pooling mismatch")
        results.append(
            dict(
                example=r["example"],
                published_label=r["published_label"],
                front=a,
                back=b,
                logit=score,
                flag=int(score >= 0),
            )
        )
    write_rows(REPORT / "late_check.csv", results)
    print(results)


if __name__ == "__main__":
    main()
