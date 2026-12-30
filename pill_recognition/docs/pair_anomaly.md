# Two-photo anomaly detection after identification

The screen asks whether the two photos look consistent with a single reference product. It cannot establish where the pill came from, what it contains or whether it is safe. An authentic product can differ from a catalog image. A counterfeit may look identical on both sides. See the [DEA laboratory findings](https://www.dea.gov/counterfeit-pills).

## Results

**Only 5 of 16 published counterfeit examples triggered a flag.** Six looked consistent and five had ambiguous IDs. Restrict use to visual consistency research. Both sides of a counterfeit may agree with each other and with the closest reference. Publishing sources, image quality and product coverage also differ from ePillID.

| Published label | Flagged | Inconclusive | Real-looking |
|---|---:|---:|---:|
| Counterfeit | 5 | 5 | 6 |
| Agency-labeled authentic | 0 | 1 | 2 |
| Presumed authentic | 1 | 4 | 3 |

These 27 [published pairs](dual_view.md#data-and-label-provenance) were excluded from this model's fitting and selection. They appeared in earlier project experiments. The small sample, publication-level labels and lack of independent physical verification preclude a reliable estimate of phone-camera counterfeit detection accuracy.

### Detecting swaps between different products

The training split contributed 659 product-matched pairs and 1,318 constructed swaps. [Iteration 11](../evaluation/screening/anomaly/iterations.json) combined the logistic regression on all 21 pair features, V12 reference discrepancy and ID ambiguity with relative weights of 4, 1 and 0.25. It improved [validation balanced accuracy](../evaluation/screening/anomaly/validation.json) from 76.58% for reference discrepancy alone to 85.97%. Five further configurations failed to improve it. Selection ended at 16 of 20, with the cutoff fixed at 0.437663 before testing.

| Screen | False flags on matched pairs | Random swaps detected | Lookalike swaps detected | Balanced accuracy |
|---|---:|---:|---:|---:|
| Prior V12 alerts, validation | 35/221 | 181/221 | 88/221 | 72.51% |
| Selected, validation | 20/221 | 214/221 | 144/221 | 85.97% |
| Prior V12 alerts, test | 32/225 | 186/225 | 87/225 | 73.22% |
| Selected, test | 22/225 | 223/225 | 137/225 | 85.11% |

The [test split](../evaluation/screening/anomaly/test.json) contained 145 product IDs. At the constructed two-to-one mismatch ratio, the model classified 563 of 675 rows correctly (83.41% accuracy, 0.923 ROC AUC). V12 correctly identified 206 of 225 matched pairs (91.56%). Of 186 matched pairs marked real-looking, six had the wrong ID. Of the 88 missed lookalike swaps, 70 were real-looking and 18 inconclusive.

File size and border brightness differences alone achieved 0.616 and 0.640 test ROC AUC. Balancing both across conditions yielded 84.74% balanced accuracy (common count 141 per condition). The corresponding validation score was 85.16% (139 per condition). These diagnostics show that the benchmark contains shortcuts. See [controls and limitations](#controls-and-limitations) for the calculation.

## Screen two photographs

From the repository root, with the existing V12 environment, checkpoints, ePillID gallery and `pill_visual_screen.pth` installed, run

```bash
.venv/bin/python -m pill_recognition.scripts.screen_anomaly --front front.jpg --back back.jpg
```

Each photo should be a tight crop of a centered, in-focus face on a dark background. The [photo checks](pill_authenticity.md) handle EXIF orientation and reject identical inputs. They cannot verify that two photos are of the same physical pill. This command leaves the existing V12 screen and verified classifier unchanged.

The command returns the top two IDs, ranking gap, reference discrepancy, differences in shape and color, and the penalty for matching the two faces to one common gallery product. The anomaly score runs from 0 to 1. Its cutoff is specific to this experiment. It has no interpretation as a probability of counterfeiting.

| Research label | Meaning |
|---|---|
| `counterfeit_suspected` | The anomaly score reached the review cutoff. Different products, bad photos or an unfamiliar product can trigger this flag. |
| `inconclusive` | No anomaly flag, but V12's leading IDs were too close. |
| `real_looking` | No anomaly flag and a sufficient identification margin. A visual match gives no assurance of authenticity. |

The separate `authenticity` field always reads `undetermined`. Use [independent verification records](pill_authenticity.md#training-on-verified-samples) for any future authenticity evaluation.

### Reproduce a false alarm

The first validation pair illustrates why the label needs care. The CLI identified the expected product `00006-0277-54_16160B30` and returned 0.48552, above the 0.43766 threshold. This is a false flag for a same-product pair. Its authenticity is unknown.

```bash
photos=pill_recognition/data/raw/ePillID_data/classification_data/fcn_mix_weight/dc_224
.venv/bin/python -m pill_recognition.scripts.screen_anomaly --front "$photos/2347.jpg" --back "$photos/3683.jpg"
```

## Method

1. Freeze the existing ResNet-18 and V12 gallery matcher. Rank products using both photos. Use the predicted winner for all reference checks, even when identification is wrong.
2. Compare each face's color and proportions using interior samples. Match the two halves in both orientations to accommodate capsules. For each of three ResNet feature scales, compare the two faces and measure how much similarity is lost by requiring both to match opposite sides of a single reference product.
3. Fit a shrinkage Mahalanobis distance on product-matched controls, logistic models on different feature subsets and boosted trees of depths one through three on matches and mismatches. Each matched row has twice the weight of a single mismatch in supervised training.
4. Evaluate combinations with V12's reference discrepancy and optionally its ranking gap. Use validation medians and interquartile ranges for scaling. All combinations include the reference discrepancy. Choose the threshold maximizing balanced accuracy subject to at most 10% false flags on matched validation rows. This exploratory operating point has no clinical validation.
5. Select by validation balanced accuracy, breaking ties by ROC AUC. After at least ten rounds, stop after five consecutive rounds without improvement or at twenty total. Freeze [numeric parameters](../evaluation/screening/anomaly/selected.json) before testing. [Iteration history](../evaluation/screening/anomaly/iterations.json) includes thresholds and validation counts.

## Controls and limitations

The ePillID consumer pairs are grouped by product. There are no physical pill IDs. Within each split, every front and back appears once in each condition. The random controls use a seeded assignment with different product IDs. The harder controls maximize similarity between the two source products' consumer fronts under the same constraint and use the other product's back. Identity labels determine allowable swaps and evaluation targets only. Some random and lookalike controls can coincide. The report counts those repeats. The trials share photos and cannot be treated as independent specimens.

Consumer product IDs and exact image bytes must be disjoint across training, validation and testing. Gallery references are shared by design. Different IDs may have indistinguishable reference images. Collection conditions may also correlate across faces. The matched test photos have appeared in earlier project evaluations. A new independently collected phone dataset is needed to evaluate generalization.

Two fixed diagnostics check whether nuisance information alone orders mismatches above matched pairs. They use the absolute difference in log file size and the absolute difference in mean grayscale brightness of the outer eight pixels, respectively. Neither enters model fitting or selection. An ROC AUC of 0.5 indicates chance ranking. For a sensitivity check, split each diagnostic into quartiles pooled across the three conditions within each evaluation split. In each of the 16 joint bins, reweight the three conditions to the smallest of their counts. This gives each condition the same distribution across bins and drops bins without overlap. The common count is the sum of bin minima per condition. This post hoc analysis keeps both model and cutoff fixed. It cannot exclude residual differences within bins or other shortcuts such as shared capture conditions or crop geometry.

For the binary control task a flag means mismatch. Balanced accuracy averages the matched-pair acceptance rate and the mean detection rate across random and lookalike swaps. Unflagged ambiguous pairs remain in the binary denominator and are listed separately in the research decisions. The legacy screen's review and inconclusive outcomes are both counted as alerts for comparison. It has different thresholds. Product identification accuracy is a separate endpoint.

## Reproduction

The [training command](../training/train_anomaly.py) requires the same local checkpoints and data as the [V12 screen](pill_authenticity.md). The evaluation also uses the 27 published pairs from the [dual-view pilot](dual_view.md). The repository tracks the fitted anomaly parameters and reports. Large upstream checkpoints and image files remain local.

```bash
.venv/bin/python -m pill_recognition.training.train_anomaly
.venv/bin/python -m pill_recognition.training.train_anomaly --evaluate
.venv/bin/python -m unittest discover -s tests
```

The first run builds local feature caches. The evaluation command loads the saved model without fitting or threshold selection. The [validation rows](../evaluation/screening/anomaly/val.csv) and [test rows](../evaluation/screening/anomaly/test.csv) identify both source products and each predicted winner. [Published comparisons](../evaluation/screening/anomaly/test.json) remain separate from the synthetic control metrics.
