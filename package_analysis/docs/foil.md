# Blister print inspection

This experimental command compares a photo to **one specified blister reference** after product identification. It flags possible changes to the printed strength, lettering, logo and stable printed information. It cannot establish authenticity, contents or safety. No laboratory-confirmed counterfeits are present in these tests.

## Results

**Neither test reached 95% balanced accuracy.** Iteration 16 won on validation using the stroke features, conventional visual comparisons, OCR and original-color CNN features. The selected classifiers have depth four and weight untouched training fields three times as heavily as a control. Validation balanced accuracy was 93.57%. The highest standard validation score was 95.01% in run 11, which flagged 41 of 168 scored unmodified photos. Run 16 flagged 20 of 168.

| Standard paired test | Changes detected | Unchanged controls flagged | Balanced accuracy |
|---|---:|---:|---:|
| Original eight products, previous head | 76/76 | 27/76 | 82.24% |
| Original eight products, blister heads | 63/76 | 3/76 | **89.47%** |
| Additional five products, previous head | 268/271 | 92/271 | 82.47% |
| Additional five products, blister heads | 212/271 | 2/271 | **88.75%** |

| Unmodified photos | Review | Inconclusive | No visual discrepancy |
|---|---:|---:|---:|
| Original 40, previous head | 24 | 15 | 1 |
| Original 40, blister heads | 9 | 21 | 10 |
| Additional 160, previous head | 86 | 73 | 1 |
| Additional 160, blister heads | 10 | 111 | 39 |

On the original test, reviews fell **62.5%** relative to the [previous head](print_audit.md). Nine former reviews showed no discrepancy, six became inconclusive, and no new photos triggered review. Thirteen original and 69 additional photos failed alignment. On the additional products, reviews fell by 76, with 38 more inconclusive outcomes and 38 more photos showing no discrepancy. Among aligned originals the new model flagged 9/27. Among aligned additional photos it flagged 10/91. The additional 39 photos showing no discrepancy came entirely from two products with no annotated number. All three products with annotated numbers on that holdout ended in review or abstention.

### Where performance changes

| Field | Original changes detected | Original controls flagged | Additional changes detected | Additional controls flagged |
|---|---:|---:|---:|---:|
| Numeric strength | 17/17 | 0/17 | 49/50 | 0/50 |
| Typography | 16/26 | 3/26 | 49/88 | 2/88 |
| Logo | 5/6 | 0/6 | 30/45 | 0/45 |
| Printed information | 25/27 | 0/27 | 84/88 | 0/88 |

* Typography accounted for 10 of 13 missed changes on the original test and 39 of 59 on the additional test. Both slant and stroke-weight changes were missed.
* On original photos, the stable information field triggered all nine reviews. On the separate logo and line test with camera controls, the model detected 30/33 edits and flagged 11/33 controls on the original products (78.79% balanced accuracy). It detected 108/133 edits and flagged 6/133 controls on the additional products (88.35%).
* OCR read every redrawn digit string correctly on both test sets. On **unmodified** photos it matched only 5/17 and 4/50 eligible numeric fields. A simulated digit score cannot establish recognition of real printed strengths.
* Excluding images within eight perceptual hash bits of their reference removed one original photo and no additional photos. Balanced accuracy was then 89.73% and 88.75%. Giving each product equal weight instead of each pair yielded 89.67% and 87.55% on the full tests.

See the [test metrics](../evaluation/foil/results.json), [previous head on the additional products](../evaluation/foil/holdout_baseline.json), [field scores](../evaluation/foil/scores.csv) and [photo decisions](../evaluation/foil/photos.csv). The default packaging workflow stays unchanged. Before deployment, collect independent, labeled printed faces with legible numbers across foil bends and lighting, plus physical examples of changed lettering and logos. Require separate specimens and capture sessions for final evaluation.

## Run an inspection

From the repository root, with the V1 reference crops, ResNet-18 weights and English EasyOCR model available, run

```bash
python -m package_analysis.scripts.inspect_blister --image blister.jpg --claim Acemiz
```

The claim is a case-sensitive ID in the [annotation catalog](../data/foil_regions.json). An unknown claim returns the available IDs. Use an image of the printed face. The experiment assumes that the claim and reference face are correct. Product retrieval and camera capture are outside this evaluation.

* **Review** means at least one field exceeded its own cutoff. A review flag is a request for human comparison. Scores are ranking signals.
* **Inconclusive** covers insufficient registration, missing fields and uncertain or disagreeing strength readings below the review cutoff. An unsupported or obstructed view cannot be cleared.
* **No visual discrepancy detected** applies only to the marked fields. Some products have no annotated strength or logo. The number covers one component and the displayed unit is taken from the reference. Numeric confirmation requires a matching OCR vote with at least 0.5 support. Support is the sum of confidences for that reading divided by four.

## Design and data

We used the existing [Pharmassist v1 collection](https://data.mendeley.com/datasets/zbnhmbbymd/1) by Kapilesh N, Tharaka P, Eesha C, Rekha D and Bhargavi R under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Images were resized, aligned, annotated and transformed for research. The [earlier retrieval study](generalization.md) includes the additional original photos used here. A gallery ID identifies the source folder and may cover partial, worn or inconsistent designs. The selected reference defines the actual print being compared.

The 32 references have 100 hand-marked fields, including 20 numbers and 16 marks. No reference photo is used as a query. Each product appears in one partition. The study retains failed registrations in the [attempt log](../evaluation/foil/alignments.csv).

| Partition | Products | Photos | Aligned | Field examples including controls and edits |
|---|---:|---:|---:|---:|
| Training | 14 | 458 | 408 | 4,989 |
| Validation | 5 | 211 | 169 | 2,025 |
| Original blister test | 8 | 40 | 27 | 294 |
| Additional product holdout | 5 | 160 | 91 | 1,079 |

The holdout includes 25 original query photos and 135 additional photos from the same collection. These five products were held out from this anomaly study. Photos were previously available for other project tasks. The original eight products have been evaluated before. Neither partition establishes independence of specimens, camera sessions, sites or lots. The archive has no reliable identifiers for those groups.

### Features and selection

1. Retain the previous border trim, robust landmark registration and field extraction to compare the same eligible patches. Normalize slow illumination changes by removing local brightness and dividing by local contrast. This reduces shading but cannot recover saturated pixels.
2. Compare normalized strokes, ink occupancy, orientation and distance inside strokes. Search up to four pixels in each direction within twelve tiles for local agreement on curved foil. Compare standard and illumination-corrected images at three stages of the frozen ResNet-18. Read numeric fields four ways with EasyOCR, varying aspect ratio and sharpening. No agreement vote can change the observed text to the expected value.
3. Fit four separate gradient-boosted classifiers per iteration. The [20 trials](../evaluation/foil/validation.json) combine five feature sets, two tree depths and two training weights on unmodified fields. Every field uses 72 boosting stages. The classifiers consume image comparisons and OCR agreement. They have no product, camera, file, challenge or split identifiers.
4. Choose field cutoffs on validation to reward detection and penalize alarms on both controls and unmodified photos. Rank runs by 80% standard balanced accuracy plus 20% camera-control balanced accuracy, minus 0.30 times the original-photo alarm rate among scored photos. Freeze the [selected heads and thresholds](../evaluation/foil/selected.json) before either test. The training script checks that exported scores match scikit-learn.

### What accuracy measures

The [original protocol](print_audit.md#controlled-changes) creates one simulated edit and one paired control after registration. Digits are redrawn in both versions, with separate font families for training, validation and each test. Typography changes simulate slant or thicker strokes. Logo and line edits replace part or all of a region, or obscure part of the logo. Donors belong to the same split. Original logo and line controls use reference pixels. A second test uses camera pixels for those controls and unchanged portions of the edit. It reuses the same fields, so its results are reported separately.

Balanced accuracy averages sensitivity to edits and specificity on paired controls. The classes have equal sizes. Unmodified photos have no intentionally introduced discrepancy. We count reviews on them as operational false alarms. Inconclusive photos are reported separately and never counted as successful matches. Multiple field examples from one image are correlated. These experiments cannot measure performance on physical print alterations photographed in the field.

## Reproduction

Follow [V1 preparation](verification.md#rebuild) and run the [additional image preparation](generalization.md#reproduction) command for the extra Pharmassist photos. The project dependencies include scikit-learn, OpenCV, Torch, torchvision and EasyOCR. Run these commands from the repository root.

```bash
python -m package_analysis.training.generalization.data
python -m package_analysis.training.foil.data
python -m package_analysis.training.foil.features
python -m package_analysis.training.foil.train
python -m package_analysis.training.foil.evaluate
python -m package_analysis.training.foil.baseline
python -m unittest package_analysis.tests.test_foil
```

The study used Apple MPS for batched OCR and ResNet extraction. Floating-point results may vary across devices. Raw images, alignment arrays and feature caches remain local. The evaluation checks previous field IDs, edit types, cases and targets before reporting the original test comparison.
