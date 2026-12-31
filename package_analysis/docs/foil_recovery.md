# Blister typography, secondary references and OCR recovery

The experimental inspector improves detection of simulated typography changes and resolves more photographs. **Both tests remain below 95% balanced accuracy and false alarms increased.** Keep the previous default workflow. This study has no verified counterfeit labels and cannot establish authenticity, chemical contents or safety.

## Same paired tests

The [previous blister study](foil.md) supplies the exact same aligned fields, paired controls and simulated changes. Both classes have equal counts. Balanced accuracy averages edit sensitivity and specificity on the controls.

| Test | Previous balanced accuracy | New balanced accuracy | Changes detected | False alerts on controls |
|---|---:|---:|---:|---:|
| Original eight products | 89.47% | 90.79% | 63 → 66 of 76 | 3 → 4 of 76 |
| Additional five products | 88.75% | 91.88% | 212 → 237 of 271 | 2 → 10 of 271 |

| Field | Original changes detected | Additional changes detected |
|---|---:|---:|
| Typography | 16 → 20 of 26 | 49 → 75 of 88 |
| Numeric strength | 17 → 17 of 17 | 49 → 50 of 50 |
| Logo | 5 → 5 of 6 | 30 → 24 of 45 |
| Printed information | 25 → 24 of 27 | 84 → 88 of 88 |

All 14 new-model false alarms on the standard controls occurred on typography. The separate logo and line stress test uses actual camera pixels in the controls. Balanced accuracy on that harder test **fell** from 78.79% to 75.76% and from 88.35% to 86.84%. The standard controls for these two fields are easier because they use reference pixels.

## Unmodified photographs

Every attempted photograph is counted, including failures. A review is an alert for a person to check. An inconclusive result still needs another image or manual inspection.

| Group | Aligned | Review | Inconclusive | No visual discrepancy |
|---|---:|---:|---:|---:|
| Original 40, previous | 27 | 9 | 21 | 10 |
| Original 40, new | 33 | 14 | 13 | 13 |
| Additional 160, previous | 91 | 10 | 111 | 39 |
| Additional 160, new | 139 | 39 | 68 | 53 |

Of 132 previously inconclusive photos, 81 stayed inconclusive, 33 triggered review and 18 showed no discrepancy. One previously clear photo also triggered review. All 19 previous reviews remained reviews. Registration improved from 118/200 to 172/200. The 54 new alignments yielded seven comparisons with no discrepancy, 23 reviews and 24 inconclusive outcomes. Typography triggered all 20 reviews on secondary references in the additional five products. The secondary matches are excluded from the fixed paired benchmark because they have no corresponding historical edits.

Two original photos labeled Allegra visibly show 120 mg. The primary reference shows 180 mg. A secondary 120 mg template triggered a variant warning on both. This is evidence of a different printed strength within the same dataset label. Both photos were previously inconclusive. They remain in the table. Setting them aside leaves 12 reviews among the other 38 photos, up from nine. The remaining unmodified photos are operational controls without independently verified variant or authenticity labels.

### Numeric results

Among previously eligible, unmodified numeric patches the chosen reading matched the enrolled number on 8/17 original and 22/50 additional fields, up from 5/17 and 4/50. Only 8/17 and 14/50 were both stable and correct. Five and nine other readings respectively were stable but disagreed with the reference. These cannot clear a photo. Accuracy on re-rendered digits is a poor substitute for reading real foil.

See the [test metrics](../evaluation/foil_recovery/results.json), [paired field scores](../evaluation/foil_recovery/scores.csv), [photo transitions](../evaluation/foil_recovery/photos.csv) and [secondary reference decisions](../evaluation/foil_recovery/alternate.json).

## Method and limitations

* **Typography.** Compare gradients, changes in stroke direction, row displacement, ink thickness and color. Estimate dense optical flow on locally normalized fields and use only the smooth, bounded part to compensate for bending. Preserve residual measurements to distinguish local print changes from deformation. The original frozen ResNet-18 comparisons are retained.
* **Strength.** Supplement the original four readings with ten EasyOCR views across contrast, sharpening, binarization and aspect ratios. The optional subwindows isolate digits from neighboring symbols or text. The decoder uses the reference length without receiving its digits. The winning candidate needs at least three votes, 0.20 summed confidence per view and a 0.15 lead per view for independent support. Contradictory strong readings defer. A visual alarm takes priority. Only the marked numeric component is read. The unit comes from enrollment.
* **Registration.** Preserve any successful primary registration. On failure, try the [13 additional annotated references](../evaluation/foil_recovery/references.json) across nine products where available. Rank valid projective fits by landmark count times the square root of reference coverage. Require at least 12 inliers, 6.5% landmark coverage, appropriate geometry and sufficient visible field pixels. Never substitute a query for an enrolled reference. A stronger match to a different annotated strength triggers review even if OCR is inconclusive.
* **Selection.** Train four field classifiers per iteration across five feature sets, two boosting depths and two weights for original examples. Reuse 14 training and five validation products. Select field cutoffs on validation. Rank configurations by 80% standard and 20% camera-control balanced accuracy, less 0.26 times the unmodified validation alarm rate on scored photos. [Run 6](../evaluation/foil_recovery/validation.json) won with 96.93% standard validation accuracy and 17/168 photos flagged. It uses optical flow, changes in ink features, both OCR methods and the baseline features. The [frozen model](../evaluation/foil_recovery/selected.json) was selected before scoring the paired tests.
* **Independence.** Test products are disjoint from fitting and calibration. These are repeat tests from the same Pharmassist collection. Prior errors, sample fields and failed alignments informed development, including the secondary enrollment and crop design. Alternate templates were chosen after examining registration coverage, so coverage gains are exploratory. Multiple photos can show the same physical blister. New lots, sessions and independently annotated wrong-strength and altered-print examples are needed for a prospective evaluation.

## Run and reproduce

From the repository root with the [previous study's caches](foil.md#reproduction), inspect a printed face against a case-sensitive product ID.

```bash
python -m package_analysis.scripts.inspect_recovery --claim Acemiz --image blister.jpg
```

To rebuild, first reproduce the previous study including its image, registration and feature caches. Use the same original manifest order. Run the following commands in sequence. Source images and feature arrays remain local.

```bash
python -m package_analysis.training.foil_recovery.data
python -m package_analysis.training.foil_recovery.gallery
python -m package_analysis.training.foil_recovery.fields
python -m package_analysis.training.foil_recovery.ocr
python -m package_analysis.training.foil_recovery.train
python -m package_analysis.training.foil_recovery.alternate
python -m package_analysis.training.foil_recovery.evaluate
python -m unittest package_analysis.tests.test_foil_recovery
```

The evaluation checks paired IDs, actions and targets against the earlier report. The cached photographs are already standardized. Passing an already compressed cache JPEG through the command again may change OCR and landmarks slightly. The source, license, preprocessing and specimen limitations are detailed in the [original blister documentation](foil.md#design-and-data).
