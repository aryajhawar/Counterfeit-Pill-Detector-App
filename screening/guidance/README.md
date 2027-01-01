# Packaging-guided pill verification

This opt-in research mode uses CNN 2 to read a package claim and CNN 1 to compare the tablet with the corresponding reference. The original three-branch decision rules are unchanged. It has **no verified counterfeit accuracy**. The existing collection has no independently verified package and pill photos linked by physical sample ID.

## Where the labels came from

We searched NLM DailyMed for the package codes shared by the RxImage data and a unique ePillID reference in the existing validation or test split. We included seven additional codes to probe published examples. The [retrieval log](../evaluation/guidance/artwork.csv) contains 252 lookups. We found 53 distinct panels, 170 codes had no listing from the queried formats, 27 results lacked an unambiguous panel and two requests timed out. A missing listing says nothing about whether a medicine is genuine.

The [downloader](artwork.py) queries [DailyMed listings](https://dailymed.nlm.nih.gov/dailymed/webservices-help/v2/spls_api.cfm), reads the structured label and keeps a package panel only when its text names a single matching normalized code and it references a single image. See [DailyMed media](https://dailymed.nlm.nih.gov/dailymed/webservices-help/v2/spls_setid_media_api.cfm) and [FDA code formats](https://www.fda.gov/drugs/electronic-drug-registration-and-listing-system-edrls/national-drug-code-format). Each panel has a source URL, label version and SHA-256 checksum. Artwork stays local under `package_analysis/data/raw/dailymed_guidance`. The index and derived scores are in Git.

**Evaluation scope.** We enrolled the original artwork and queried a perspective-shifted, resized, JPEG-compressed version of each panel. The originals are available to the gallery in both splits. This measures tolerance to those changes on the same artwork, with no independent camera captures. Package-to-pill links are constructed by product code. The printed claim is extracted from pixels without the expected product or filename. Codes, artwork and the supplied claim may all be copied. No result verifies the pill's contents or safety.

## How decisions work

1. CNN 2 uses its existing ResNet-18 encoder and learned package similarity projection. The best artwork must reach 0.70 similarity and lead the next by at least 0.01. Apple Vision reads the image in four orientations. Printed NDCs require explicit separators. The barcode path checks a narrow numeric GTIN format against the enrolled ten digits and validates its [check digit](https://www.gs1us.org/tools/check-digit-calculator). Other barcode formats cannot supply a claim.
2. [The reader](reader.py) requires an explicit matching code. Differing readable codes or a strength conflict give an inconclusive result. Name and labeler token matches are weak evidence. They never supply a product on their own. Strength checking uses visible mg and mcg strings, so irrelevant numbers or OCR errors can block a claim. Missing strength information remains unknown. No date, batch or manufacturer authenticity is established.
3. For a registered two-view product, compare the [automatic and supplied-ID pill scores](../../pill_recognition/docs/product_profile.md) after subtracting each original threshold. The [selected policy](../evaluation/guidance/selected.json) gives the package-guided score 60% and the automatic score 40%. A combined score at least 0.11387 triggers review. These deviations have no probability calibration. With one face or only an RxImage template available, the earlier single-product screen runs separately without the new calibration.
4. A missing, conflicting or unsupported package leaves the result inconclusive. A consistent result describes only the comparisons that ran. All outputs retain `authenticity="undetermined"`.

## Twenty validation trials

The [calibration](fit.py) ran four evidence policies crossed with five weights from 20% to 100% on the package-guided score. Policies require both printed code and barcode, printed code, either with name/labeler/dose corroboration, or either alone. Every policy requires the artwork and conflict checks. The ResNet weights stayed frozen. Trial 18 won on 26 validation products, with eight resolved. The threshold for each candidate was selected on validation only with at most 5% false flags among resolved matched pairs. The utility gives one point per resolved matched pair, three per detected lookalike swap, one per detected random swap and two per wrong package detected. Each false flag loses six points. Abstentions earn nothing. Ties favor higher matched coverage then earlier trials.

The catalog test covers 21 other products with 32 matched pill pairs, out of 145 products and 225 pairs in the larger catalog test. Each front also appears with a lookalike or random back. A fourth condition keeps the matched pair and substitutes the next enrolled product's package cyclically within the same split. The pill-only baseline has no way to see this substitution. Repeated views of a product and repeated uses of a package are correlated. The [input builder](collect.py) reuses prior scores only for identical photo and reference IDs and runs fresh comparisons for changed claims.

| Test condition | Resolved / 32 | Guided flags | Automatic pill-only flags on same rows | Inconclusive |
|---|---:|---:|---:|---:|
| Matched | 6 | 0 | 1 | 26 |
| Lookalike back | 6 | 2 | 3 | 26 |
| Random back | 6 | 6 | 6 | 26 |
| Different package | 9 | 9 | 0 | 23 |

The selected reader resolved five of 21 test labels correctly. It left 16 unresolved. The apparent reduction in false flags on the six resolved matched pairs is uncertain. A paired bootstrap over five products gives a 95% interval for the change of −60 to 0 percentage points. These numbers cannot establish a significant reduction. Only 9/32 wrong-package cases were flagged overall. A separate [text-only check](../evaluation/guidance/unrelated.json) found no enrolled codes in 66 mobile and 265 blister queries from the existing CNN 2 data.

[All trials](../evaluation/guidance/trials.json) · [Validation](../evaluation/guidance/val.csv) · [Test](../evaluation/guidance/test.csv) · [Metrics](../evaluation/guidance/results.json) · [Package evidence](../evaluation/guidance/evidence.json)

## Published counterfeit scenarios

The [scenario report](../evaluation/guidance/published_scenarios.csv) tests the available brand and strength combinations for the Ortiz and Green single-face images. It reuses 21 examples under 49 possible claims, including three possible strengths each for Viagra and Cialis. The corresponding package was never observed. These hypothetical combinations cannot be counted as 49 separate pills. The fast reader resolved two Cialis panels. Across those two claims the detector flagged four of 12 counterfeit scenarios and one of two control scenarios. The other 35 combinations remained inconclusive. The correct strength is unknown for the Ortiz photos. A declaration that a pill is the wrong strength cannot be made from this exercise.

## Accurate OCR diagnostic

After seeing the low read rate we repeated the same probes using Apple Vision's accurate mode, leaving trial 18 and its threshold frozen. This was an exploratory check after selection. On [the same test inputs](../evaluation/guidance/accurate/test.csv), 13/21 labels resolved and all 13 matched their enrolled ID.

| Condition | Resolved / 32 | Guided flags | Automatic flags on same rows | Inconclusive |
|---|---:|---:|---:|---:|
| Matched | 19 | 0 | 1 | 13 |
| Lookalike back | 19 | 11 | 14 | 13 |
| Random back | 19 | 18 | 19 | 13 |
| Different package | 21 | 21 | 0 | 11 |

The [paired interval](../evaluation/guidance/accurate/results.json) for the matched false-flag change was −18.75 to 0 percentage points. Among [the hypothetical published scenarios](../evaluation/guidance/accurate/published_scenarios.csv), six of 35 resolved counterfeit scenarios were flagged. All six came from four Cialis images. Two of seven resolved control scenarios were flagged. Seven further scenarios were inconclusive. No original package was available to determine which scenario, if any, was correct. The discrepancy across strengths is a reason to collect physical pill and package pairs before interpreting these results as counterfeit detection.

## Reproduction

Use the repository environment. The JSON, CSV and test fixtures are checked in. The following recalibrates from the saved input measurements without downloading images.

```bash
.venv/bin/python -m screening.guidance.fit
.venv/bin/python -m unittest screening.tests.test_guidance
```

For image inference use macOS with Swift and Vision, [CNN 1 product references](../../pill_recognition/docs/product_profile.md), the [CNN 2 environment](../../package_analysis/docs/verification.md), RxImage and local weights. Run these from the repository root. The first command restores missing artwork from the recorded URLs and checks the hashes. An updated label may fail that check. The optional discovery command with `--discover` rebuilds the inventory and requires fresh calibration.

```bash
.venv/bin/python -m screening.guidance.artwork
swiftc -O package_analysis/scripts/read_pack.swift -o package_analysis/data/processed/verification/read_all
swiftc -O package_analysis/scripts/read_pack.swift -o package_analysis/data/processed/verification/read_guidance
.venv/bin/python -m screening.guidance.collect
.venv/bin/python -m screening.guidance.fit
.venv/bin/python -m screening.guidance.scenarios
.venv/bin/python -m screening.guidance.accurate
```

Use a tight, upright package label crop including the product code, and distinct front and back tablet crops. The live command never requires a typed product ID. Omit `--back` for the single-view reference path. Add `--accurate` to request the slower reader.

```bash
.venv/bin/python -m screening.guidance.screen --package label.jpg --front front.jpg --back back.jpg
```

Keep this mode opt-in. The next validation set should include independently photographed packages, multiple lots and camera conditions, and genuine and verified counterfeit tablets linked to those packages by sample ID. Hold out lots and collection sites, and count inconclusive results alongside misses and false flags.
