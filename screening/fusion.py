"""Late fusion for one physical tablet and one explicitly mapped product claim."""

import math
from dataclasses import asdict, dataclass
from typing import Literal

WEIGHTS = {"pill": 0.35, "package": 0.25, "spectrum": 0.40}


@dataclass(frozen=True)
class Evidence:
    status: Literal["support", "review", "inconclusive"]
    reason: str
    consistency: float | None = None
    observed: str | None = None
    raw: float | None = None
    threshold: float | None = None

    def __post_init__(self):
        if self.status not in ("support", "review", "inconclusive"):
            raise ValueError("Unknown evidence status")
        if self.consistency is not None and not 0 <= self.consistency <= 100:
            raise ValueError("Invalid consistency index")
        if self.status == "support" and (self.consistency is None or self.consistency < 50):
            raise ValueError("Support requires a scaled measurement above the cutoff")
        if self.status == "inconclusive" and self.consistency is not None:
            raise ValueError("Cannot assign a score to inconclusive evidence")


def unavailable(reason):
    return Evidence("inconclusive", reason)


def compare(kind, row, expected, scale):
    """Convert model-specific measurements to consistency with the claimed product.

    The matched validation median maps to 75, the native threshold to 50.
    A different product invalidates the continuous score for this claim.
    """
    if not expected:
        return unavailable("No enrolled claim")
    if kind == "pill":
        value, observed = row["anomaly_score"], row["identified"]
        ambiguous = row["ambiguous_id"]
    elif kind == "package":
        if row.get("claim") != expected:
            return unavailable("Package score belongs to a different claim")
        if row["result"] == "Inconclusive":
            return unavailable(row.get("reason", "Package score near cutoff"))
        value, observed = row["score"], row["closest"]
        ambiguous = False
    elif kind == "spectrum":
        if row.get("claim") != expected:
            return unavailable("Spectrum belongs to a different claim")
        value, observed = row["distance"], row["cnn_product"]
        ambiguous = False
    else:
        raise ValueError("Unknown modality")

    cutoff = row["threshold"]
    if not observed or not all(math.isfinite(v) for v in (value, cutoff)):
        return unavailable("Invalid measurement or product")
    if not math.isclose(cutoff, scale["threshold"], rel_tol=1e-6):
        return unavailable("Model cutoff differs from validation scale")
    if kind == "spectrum":
        if value < 0 or cutoff < 0:
            return unavailable("Invalid spectral distance")
    elif not (0 <= value <= 1 and 0 < cutoff < 1):
        return unavailable("Invalid image score")
    if kind == "package" and abs(value - cutoff) < 0.025:
        return unavailable("Package score near cutoff")
    if kind == "pill" and ambiguous:
        if value >= cutoff:
            return Evidence(
                "review", "Imprint anomaly with ambiguous identity", None, observed, value, cutoff
            )
        return unavailable("Ambiguous pill identification")
    conflict = observed != expected and not ambiguous
    if conflict:
        return Evidence(
            "review", "Closest product differs from claim", None, observed, value, cutoff
        )
    direction = 1 if kind == "package" else -1
    margin = direction * (value - cutoff)
    alert = margin < 0 or (kind == "pill" and margin == 0)
    anchor = scale.get("median")
    score = None
    if anchor is not None and math.isfinite(anchor) and direction * (anchor - cutoff) > 0:
        score = min(100.0, max(0.0, 50 + 25 * margin / abs(anchor - cutoff)))
    if alert:
        return Evidence("review", "Outside reference limits", score, observed, value, cutoff)
    if score is None:
        return unavailable("Missing or degenerate matched validation scale")
    return Evidence("support", "Within reference limits", score, observed, value, cutoff)


def fuse(evidence, *, required=tuple(WEIGHTS)):
    """Abstain on incomplete screens. Never let a high average clear an alert."""
    if not required or len(set(required)) != len(required) or not set(required) <= WEIGHTS.keys():
        raise ValueError("Invalid modality set")
    inputs = {k: evidence.get(k, unavailable("Missing input")) for k in required}
    alerts = [k for k, r in inputs.items() if r.status == "review"]
    unknown = [k for k, r in inputs.items() if r.status == "inconclusive"]
    supported = [k for k, r in inputs.items() if r.status == "support"]
    score = None
    if all(r.consistency is not None for r in inputs.values()):
        score = round(
            sum(WEIGHTS[k] * r.consistency for k, r in inputs.items())
            / sum(WEIGHTS[k] for k in inputs),
            3,
        )
    return dict(
        decision="review" if alerts else "inconclusive" if unknown else "consistent",
        consistency_index=score,
        disagreement=bool(alerts and supported),
        review=alerts,
        unresolved=unknown,
        authenticity="undetermined",
        evidence={k: asdict(r) for k, r in inputs.items()},
    )
