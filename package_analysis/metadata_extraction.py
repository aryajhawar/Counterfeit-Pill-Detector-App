"""Read explicit printing only. Missing OCR fields stay unknown."""

import re

from sklearn.feature_extraction.text import TfidfVectorizer


def fields(ocr, product):
    lines = ocr["text"]
    text = "\n".join(lines).lower()

    def after(label):
        match = re.search(r"\b(?:" + label + r")\b[ .:#-]*([^\n]+)", text)
        return match[1].strip() if match else None

    key = re.sub("[^a-z0-9]", "", product.lower())
    return dict(
        name=product if key and key in re.sub("[^a-z0-9]", "", text) else None,
        ingredient=after("active ingredient|contains|composition"),
        dosage=sorted(
            set(
                re.sub(r"\s", "", v)
                for v in re.findall(r"\b\d+(?:[.,]\d+)?\s*(?:mg|mcg|ml|gm|g|%)", text)
            )
        ),
        manufacturer=after("manufactured by|produced by|mfg by"),
        lot=after("lot|batch|batch no"),
        expiry=after("exp|expiry|expires"),
        codes=ocr["codes"],
    )


def review(query, refs, product):
    observed = fields(query, product)
    known = [fields(item, product) for item in refs]
    checks = {}
    for k, v in observed.items():
        candidates = {
            s for row in known if row[k] for s in (row[k] if isinstance(row[k], list) else [row[k]])
        }
        if not v or not candidates:
            checks[k] = "unknown"
        elif set(v if isinstance(v, list) else [v]) & candidates:
            checks[k] = "overlap"
        elif k in ("expiry", "lot"):
            checks[k] = "different lot or date possible"
        else:
            checks[k] = "review"
    return dict(observed=observed, comparison=checks)


def text_scores(queries, refs):
    def tokens(row):
        return " ".join(row["text"] + row["codes"])

    # IDF comes from enrolled reference text only.
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    if not any(vec.build_analyzer()(tokens(v)) for v in refs):
        import numpy as np

        return np.zeros((len(queries), len(refs)))
    r = vec.fit_transform([tokens(v) for v in refs])
    q = vec.transform([tokens(v) for v in queries])
    return (q @ r.T).toarray()
