# Confidence-calibrated blister ensemble

**Keep the existing workflow.** The ensemble reduced inconclusive decisions and improved one measure of calibration. It missed nine more simulated changes on the five-product test than the [previous recovery model](foil_recovery.md). Neither test reached 95% balanced accuracy. No verified counterfeit packages were used.

## Fixed field tests

Each eligible region contributes one altered patch and one matched unchanged control. Balanced accuracy is the average of sensitivity and specificity. All candidates use the same underlying test photos and the published field comparison excludes newly aligned secondary photos.

| Test | Original blister model | Recovery model | Ensemble | Ensemble edits detected | Ensemble false alarms |
|---|---:|---:|---:|---:|---:|
| Eight products | 89.47% | 90.79% | 90.79% | 66/76 | 4/76 |
| Five additional products | 88.75% | 91.88% | 90.22% | 228/271 | 10/271 |

The two tests had the same false alarm counts as recovery. All 14 came from typography. On the additional products, detection fell from 30 to 20 logos when comparing the original blister model with the ensemble. Against recovery, the ensemble missed four more logos, four more line changes and one more digit change. In the separate logo and line challenge using actual camera pixels as controls, the ensemble scored 77.27% and 84.96% versus recovery's 75.76% and 86.84%. Those cases reuse fields and must be reported separately.

## Unmodified photos

| Test and model | Review | Inconclusive | No visual discrepancy |
|---|---:|---:|---:|
| Original 40, recovery | 14 | 13 | 13 |
| Original 40, ensemble | 13 | 12 | 15 |
| Additional 160, recovery | 39 | 68 | 53 |
| Additional 160, ensemble | 39 | 56 | 65 |

Of 81 prior inconclusive photos, 13 now showed no discrepancy. One previous review changed to no discrepancy. The ensemble kept both warnings for photos labeled Allegra that show a different printed strength from the primary reference. Excluding those two known mismatch cases, 50 of 198 photos triggered review, down from 51. The others are operational controls without independent verification of authenticity or variant. These counts cannot establish the clinical false-positive rate.

On the original primary-reference numeric fields, stable matching readings increased from 8/17 to 9/17. On the additional primary fields they increased from 14/50 to 28/50. OCR still returned stable but different readings on nine of the 67 primary fields. A conflicting reading cannot clear a pack. A clear assessment covers only the specific annotated fields.

See the [full results](../evaluation/foil_ensemble/results.json), [field scores](../evaluation/foil_ensemble/scores.csv) and [photo decisions](../evaluation/foil_ensemble/photos.csv).

## Calibration and selection

The study reuses the [Pharmassist product partitions, annotations and source license](foil.md#design-and-data). Four classifiers provide field scores. Two come from the preceding studies. Two new gradient-boosted classifiers trained on 14 training products use local stroke, shear and ink measurements, either separately with OCR features or alongside the earlier CNN and deformation features.

For each of [20 configurations](../evaluation/foil_ensemble/validation.json) we fit a nonnegative logistic combination per field. We varied five expert subsets, two input scales and two penalties for false alerts. For the five validation products, each product was scored with coefficients and cutoffs fitted on the other products. The original component models had already been selected using this validation partition. Cross-fitting applies to the new calibration step only. The ranking weights standard and camera-control balanced accuracy 80/20 and penalizes reviews, deferrals and Brier error. Iteration 1 won at 96.83% standard validation balanced accuracy. Its [final coefficients](../evaluation/foil_ensemble/selected.json) were fitted on all five validation products before scoring the tests. It selected the two prior classifiers, with zero weight for the earlier classifier on typography.

The confidence diagnostics below use all previously eligible primary field rows, including unmodified observations and both control experiments. Lower is better. Ten-bin expected calibration error (ECE) measures discrepancies between average scores and observed frequencies in bins. Brier error measures mean squared prediction error.

| Test | Recovery ECE | Ensemble ECE | Recovery Brier | Ensemble Brier |
|---|---:|---:|---:|---:|
| Eight products | 0.1156 | 0.1007 | 0.1228 | 0.1228 |
| Additional five products | 0.0577 | 0.0261 | 0.0569 | 0.0586 |

The uncalibrated mean achieved lower Brier errors of 0.1188 and 0.0546. Confidence calibration improved bin agreement without reliably improving accuracy. Scores describe this artificial mix of edits and controls. They cannot estimate the probability that a package is counterfeit. Products are disjoint from fitting but these are repeat tests and multiple photos may show one physical pack.

## Use and reproduce

The experimental command accepts an exact, case-sensitive product ID. It preserves the prior registration routes and uses additional EasyOCR views plus Apple Vision on the cropped number. Vision runs locally on macOS. If it is unavailable, the command defers any otherwise clear numeric inspection. Tests with a warning or deferral still need human review. The inspector leaves authenticity undetermined.

After [preparing the recovery workflow](foil_recovery.md#run-and-reproduce), run from the repository root with the repository Python environment and macOS developer tools.

```bash
mkdir -p package_analysis/data/processed/verification/ensemble
swiftc package_analysis/scripts/read_digits.swift -o package_analysis/data/processed/verification/ensemble/read_digits
python -m package_analysis.scripts.inspect_ensemble --image blister.jpg --claim Acemiz
```

To reproduce the study with the prior caches, run the following commands in order. The evaluation checks the primary paired identifiers, actions and targets and the secondary enrollment IDs. Local arrays, OCR buffers, Swift executable and raw photos are excluded from Git.

```bash
python -m package_analysis.training.foil_ensemble.data
python -m package_analysis.training.foil_ensemble.measure
python -m package_analysis.training.foil_ensemble.vision
python -m package_analysis.training.foil_ensemble.experts
python -m package_analysis.training.foil_ensemble.train
python -m package_analysis.training.foil_ensemble.evaluate
python -m unittest package_analysis.tests.test_foil_ensemble
```
