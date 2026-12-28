"""Balanced ePillID reference mismatch controls. No counterfeit labels."""
import numpy as np
import pandas as pd
import torch

from screening.fit import DATA, SPLITS, network, extract, fit


def pairs(queries, refs, vectors, seed, hard=False):
    def views(frame):
        return torch.stack([torch.stack([vectors[a], vectors[b]])
                            for a, b in zip(frame.front_path, frame.back_path)])
    x, g = views(queries), views(refs)
    match = refs.index.get_indexer(queries.pilltype_id)
    if min(match) < 0 or len(g) < 2:
        raise ValueError("Missing reference or insufficient products")
    if hard:
        # The hardest other product in this split is a separate stress test.
        scores = torch.maximum(x.flatten(1) @ g.flatten(1).T, x.flatten(1) @ g.flip(1).flatten(1).T)
        scores[torch.arange(len(x)), match] = -torch.inf
        other = scores.argmax(1).numpy()
    else:
        rng = np.random.default_rng(seed)
        other = (match + rng.integers(1, len(g), size=len(x))) % len(g)
    ids = np.r_[match, other]
    rows = pd.concat([queries, queries], ignore_index=True)
    rows["claim"] = refs.index.to_numpy()[ids]
    rows["target"] = (rows.pilltype_id != rows.claim).astype(int)
    return (x.repeat(2, 1, 1), g[ids]), rows


def main():
    torch.manual_seed(103)
    torch.set_num_threads(3)
    model = network("mismatch")
    refs = pd.read_csv(DATA / "reference_pairs.csv").set_index("pilltype_id", verify_integrity=True)
    seen, splits = set(), {}
    for i, split in enumerate(SPLITS):
        q = pd.read_csv(DATA / f"{split}_pairs.csv")
        ids = set(q.pilltype_id)
        if seen & ids:
            raise ValueError("Overlapping product IDs")
        seen.update(ids)
        r = refs.loc[sorted(ids)]
        paths = [p for df in (q, r) for p in [*df.front_path, *df.back_path]]
        print(split, len(q), "queries,", len(ids), "products", flush=True)
        features = extract(model, paths)
        splits[split] = pairs(q, r, features, 100+i)
        if split == "test":
            splits["lookalike"] = pairs(q, r, features, 100+i, hard=True)
    fit(model, "mismatch", splits, "pill_mismatch", "ePillID product mismatch controls")


if __name__ == "__main__":
    main()
