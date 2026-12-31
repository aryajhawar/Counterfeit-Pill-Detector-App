# Fine-grained package print inspection

Use this experimental check **after** [product retrieval](generalization.md) with an exact claimed package variant. It compares the visible face with an enrolled photograph. It cannot establish contents, safety or authenticity. The source images are research examples without laboratory-confirmed authenticity. This study has no labeled counterfeits.

## Results from 20 iterations

Iteration 17 won on validation with a shared 96-unit hidden layer. The frozen head detected 189 of 190 simulated validation changes, flagged 9 of 190 paired controls and flagged none of 52 unmodified validation photos. The [test results](../evaluation/print_audit/results.json) show that this calibration transfers poorly to blisters. **Keep print inspection experimental.** The default verifier is unchanged.

### Unmodified photos with same-brand claims

We paired actual phone photos with matching and mismatching claims. Review counts include both a stronger match to an alternate template and alerts from the learned head. See the [summary](../evaluation/print_audit/natural.json) and [case-level outcomes](../evaluation/print_audit/natural.csv).

| Family | Wrong strength sent to review | Matching sent to review | Matching inconclusive | Matching with no discrepancy |
|---|---:|---:|---:|---:|
| Flumox | 31/31 | 4 | 0 | 27 |
| Diflucan | 11/11 | 0 | 14 | 4 |
| Diclac | 2/2 | 1 | 1 | 23 |
| Total | 44/44 | 5/74 | 15/74 | 54/74 |

All 31 Flumox mismatches triggered the alternative-template rule. The remaining 13 triggered logo alerts, including 12 with numeric-region alerts. **Only 12 of 44 produced a direct numeric-region alert.** Other package differences can reveal the wrong variant even when the digits are unreadable. These examples cannot measure isolated digit detection or establish counterfeit detection accuracy. The 31 Flumox photos also appear as matching controls and in the mobile test below. Do not add these counts as independent samples.

### Controlled region tests

Each entry shows alerts divided by tested regions. An alert on an unchanged control is a false alarm.

| Field | Mobile changes | Mobile controls | Blister changes | Blister controls |
|---|---:|---:|---:|---:|
| Numeric strength | 66/66 | 22/66 | 17/17 | 6/17 |
| Typography | 66/66 | 5/66 | 26/26 | 21/26 |
| Manufacturer logo | 66/66 | 0/66 | 6/6 | 0/6 |
| Stable printed information | 66/66 | 0/66 | 27/27 | 0/27 |
| Total | 264/264 | 27/264 | 76/76 | 27/76 |

Balanced accuracy across eligible region pairs was **94.89% on mobile** and **82.24% on blisters**. These are simulated changes after successful alignment. Multiple regions come from each photo. The controls for logos and information are especially easy because they use reference pixels.

### Unmodified photos with exact references

This check isolates the learned head by using the correct template directly. It bypasses the alternative-template rule. Inconclusive totals include alignment failures.

| Group | Aligned | Review | Inconclusive | No visual discrepancy |
|---|---:|---:|---:|---:|
| Mobile test | 66/66 | 7 | 9 | 50 |
| External blisters | 27/40 | 24 | 15 | 1 |

The head flagged 24 of the 27 aligned blisters. It flagged typography on 21 of 26 eligible originals and printed information on 20 of 27. Numeric OCR matched the reference on 55 of 66 mobile fields and 5 of 17 blister fields, counting all confidence levels. The next evaluation needs independent photos of unchanged blister packs across lighting and foil deformation, plus real print discrepancies labeled by field. Reserve separate products for calibration and final testing.

## What the check inspects

| Region | Evidence | Interpretation |
|---|---|---|
| Numeric strength | Printed digits, OCR disagreement, local visual features | A discrepancy in one annotated component. Units come from the enrolled reference and are not inferred from the query. |
| Product typography | Stroke weight, slant, edges and local features | The appearance of the product lettering differs. This does not identify a font. |
| Manufacturer mark | Geometry, shape, edges and local features | The mark may be missing, altered, obstructed or from a different package. |
| Stable printed information | Local image comparison and optional text readout | The selected ingredient, count, quantity or descriptive line differs. |

The [region catalog](../data/print_regions.json) maps 115 fields on 33 templates to specific enrolled photos. It covers 25 mobile package variants in 22 product families and eight selected Pharmassist blister classes. The catalog has 28 numeric fields, 33 product names, 21 logos and 33 other printed regions. Some packages have no visible manufacturer mark or suitable strength field. These are explicitly unannotated. A single marked component cannot validate an entire multi-ingredient label. Variable lot and expiry values are excluded from fixed-pixel comparison.

## Run one inspection

Use the prepared V1 mobile or Pharmassist gallery and the repository Python environment. The model needs the registered reference crops, the standard ImageNet ResNet-18 weights and EasyOCR English recognition weights. No Swift reader is needed for inference here.

```bash
python -m package_analysis.scripts.inspect_print --image package.jpg --claim flumox-500 --read-text
python -m package_analysis.scripts.inspect_print --image blister.jpg --gallery pharmassist --claim Acemiz
```

Use the exact, case-sensitive variant ID in the catalog. A family such as flumox alone returns Inconclusive and available choices. Flumox 500 and 1000 use the first annotated component number (250 and 500 respectively). These numbers were read from the photos. They are not dosage recommendations. An unknown product, incomplete view or unreadable numeric field may require another image. The JSON lists region polygons in pixel coordinates on the standardized image of the reported size. The anomaly score is a learned ranking signal, not an estimated probability of fraud.

* **Review** means at least one field exceeded the validation cutoff or an enrolled alternative variant had substantially stronger geometric support.
* **Inconclusive** covers unresolved alignment, unsupported claims, missing annotated fields and uncertain or contradictory numeric OCR below the review cutoff.
* **No visual discrepancy detected** applies only to the annotated fields examined. It cannot validate unmarked fields.

The optional `--read-text` reports line OCR against selected human transcriptions. It highlights differing words or numbers for manual review. This extra readout is outside the trained score and the reported metrics.

## Experimental design

1. Use the original [mobile and blister collections](verification.md#sources-and-partitions). Inspect the enrolled faces and label region coordinates in a 480 × 240 grid after rotation. Manually separate [variant labels](../data/print_variants.json) for Flumox, Diclac, Diflucan and Betadine. Some dataset labels group several strengths or formulations together. Treat the transcriptions as observations from specific photos.
2. Trim the 12-pixel camera rim, align landmarks using RootSIFT and a robust projective fit, check spatial coverage and allow small local translation corrections. Skip poorly supported regions. Alignment failures are counted in coverage. They never become clean passes.
3. Extract normalized stroke, projection, edge-distance and local contrast features. Add numeric OCR agreement and local and pooled cosine similarity at three stages of the frozen packaging ResNet-18. Fit a shared or field-specific head. Product IDs, case labels, camera properties and filenames are excluded from prediction.
4. Use 205 mobile query photos in the training pool, 52 validation photos, 66 test photos and 40 external photos. Diclac and Diflucan are reserved for natural wrong-strength checks. All controls and modifications from one photo remain together. The eight external products were selected for legible reference printing. They do not represent the entire 53-product blister gallery.
5. Train [20 heads](../evaluation/print_audit/validation.json) using five widths, two output structures and two weights on unmodified examples. Each receives 36 epochs. For each head, choose a strict cutoff allowing at most 5% of scorable original validation photos and 5% of matched validation control patches to trigger review. Select by mean sensitivity across the four field types, then worst-field sensitivity, balanced accuracy and original-photo false alarms. Freeze the [selected parameters](../evaluation/print_audit/selected.json) before scoring the test sets.

## Controlled changes

The synthetic experiment tests **individual regions after alignment**. Each change has a control with the same resizing and blur. No altered package files are published. The numeric challenge changes one digit while rerendering the same number in the paired control. Font families differ across splits. Typography changes simulate slant or heavier strokes. Logo challenges replace a mark from a different product or remove its center. Printed information replaces all or part of a line. Donors come from the same split. The logo and information controls use the original reference region, which makes those tests easier than edits observed through a camera.

The untouched photo check uses the actual query crops. The controlled test does not measure whether tampering would prevent initial detection, change the alignment or survive rephotography. Reports separate region classification, photo-level alarms, missed coverage and the unmodified wrong-strength comparisons. The number of independent products is small, and views of one physical package may repeat.

## Rebuild

Prepare the [V1 image and crop caches](verification.md#rebuild) in the original manifest order. The annotation builder encodes the reference choices and review labels for that exact dataset. Run from the repository root.

```bash
python -m package_analysis.training.print_audit.annotations
python -m package_analysis.training.print_audit.registration
python -m package_analysis.training.print_audit.features
python -m package_analysis.training.print_audit.train
python -m package_analysis.training.print_audit.evaluate
python -m package_analysis.training.print_audit.variants
```

The tracked [alignment log](../evaluation/print_audit/alignments.csv) and [field predictions](../evaluation/print_audit/scores.csv) identify which examples contributed. Raw photos and intermediate arrays stay in local data directories.
