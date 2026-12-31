"""Optional line-level OCR for human review. Only compare transcribed stable printing."""

import re
from difflib import SequenceMatcher

import cv2

from package_analysis.models.print_regions import gray, reader

# Literal transcriptions of selected windows on enrolled research images.
PRINTING = {
    "alphintern": "30 Film-Coated Tablets",
    "ambezim": "30 Enteric coated tablets",
    "betaderm": "Topical Cream",
    "betadine-ointment": "Topical Ointment",
    "betadine-solution": "120 ml",
    "carbamide": "30 g Topical Cream",
    "cemicresto": "Rosuvastatin",
    "cetal": "20 Caplets",
    "cholerose": "21 film coated tablets",
    "ciprofloxacin": "Broad spectrum antibiotic",
    "congestal": "20 Tablets",
    "daktarin": "40 g de gel",
    "diclac-75": "20 Retard tablets",
    "diclac-gel": "30 gm Gel",
    "diflucan-150": "1 Capsule",
    "flumox-500": "16 Hard gelatin Capsules",
    "flumox-1000": "15 Film-coated tablets",
    "fucicort": "15 g cream",
    "lamifen": "15 gm",
    "lamisil": "Terbinafine hydrochloride",
    "metronidazole": "20 Film coated tablets",
    "multirelax": "Cyclobenzaprine HCL",
    "paramol": "20 Tablets",
    "prinorelax": "Skeletal Muscle Relaxant",
    "remowax": "15 ml Ear Drops",
    "Acemiz": "10 Tablets",
    "Allegra": "Fexofenadine Hydrochloride",
    "Gestorab": "Each hard gelatin capsule contains",
    "Gluxit10": "Dapagliflozin Tablets",
    "Montair": "Montelukast Sodium Chewable Tablets USP",
}


def line_result(expected, text, confidence):
    def compact(s):
        return re.sub("[^a-z0-9]", "", s.lower())

    def numbers(s):
        return re.findall(r"\d+(?:[.,]\d+)?", s)

    a, b = compact(expected), compact(text)
    if not a or not b or confidence < 0.75:
        state = "uncertain"
    elif numbers(expected) != numbers(text):
        state = "verify printed numbers"
    elif a == b:
        state = "same"
    else:
        state = "verify wording"
    return dict(
        expected=expected,
        observed=text,
        confidence=float(confidence),
        similarity=round(SequenceMatcher(None, a, b).ratio(), 3),
        comparison=state,
    )


def read_line(patch, claim):
    expected = PRINTING.get(claim)
    if not expected:
        return dict(comparison="no transcription")
    h, w = patch.shape[:2]
    line = cv2.resize(gray(patch), (max(64, min(800, round(w * 54 / h))), 54))
    line = cv2.copyMakeBorder(line, 6, 6, 9, 9, cv2.BORDER_REPLICATE)
    results = reader().recognize(line, reformat=False)
    if not results:
        return line_result(expected, "", 0.0)
    _, text, confidence = results[0]
    return line_result(expected, text, confidence)
