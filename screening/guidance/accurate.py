"""Post-selection OCR diagnostic. Replay the frozen policy without fitting."""

import json

from screening.guidance import collect, scenarios
from screening.guidance.artwork import OUT, read
from screening.guidance.fit import dump, summarize
from screening.guidance.screen import load


def main():
    model = load()
    folder = OUT / "accurate"
    collect.main(accurate=True)
    facts = json.loads((folder / "evidence.json").read_text())
    results = {
        s: summarize(read(folder / f"{s}_inputs.csv"), facts, s, model, folder)
        for s in ("val", "test")
    }
    dump("accurate/results.json", results)
    print(results["test"], flush=True)
    scenarios.main(folder)


if __name__ == "__main__":
    main()
