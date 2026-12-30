# Adaptive ensemble for two pill photographs

**Keep the [imprint screen](imprint_anomaly.md) as the primary research decision.** The adaptive model matched its test false alarm count and missed eight more lookalike swaps. It also flagged five published comparison controls. These scores cannot establish a pill's authenticity, contents or safety.

## Comparison at fixed cutoffs

| Evaluation | Imprint | Surface | Adaptive |
|---|---:|---:|---:|
| Validation lookalike swaps caught | 177/221 | 174/221 | 169/221 |
| Validation false flags | 18/221 | 16/221 | 15/221 |
| Test lookalike swaps caught | 162/225 | 157/225 | 154/225 |
| Test random swaps caught | 223/225 | 223/225 | 223/225 |
| Test false flags | 21/225 | 25/225 | 21/225 |
| Balanced accuracy on test controls | 88.11% | 86.67% | 87.22% |
| After balancing file size and border brightness | 87.69% | 85.42% | 86.70% |
| Published counterfeits flagged | 7/16 | 11/16 | 8/16 |
| Published authentic or presumed authentic controls flagged | 0/11 | 4/11 | 5/11 |

On the [test rows](../evaluation/screening/adaptive/test.csv), the ensemble caught eight lookalike swaps missed by the imprint screen and lost sixteen of its detections. Nine previous false flags disappeared and nine new ones appeared. The ensemble's [test ROC AUC](../evaluation/screening/adaptive/test.json) rose slightly to 0.945 from 0.942 for imprint. That small ranking change did not improve decisions at the selected cutoff. The [existing controls and shortcut audit](pair_anomaly.md#controls-and-limitations) measure cross-product photo swaps. Rows reuse photos and cannot be counted as independent specimens.

### Published examples

On the [published pairs](../evaluation/screening/adaptive/published.json), the adaptive screen gained `ct_202502` and `vic_feb` over imprint and lost `example_07`. Six of the sixteen labeled counterfeits appeared visually consistent, and two were inconclusive. All five flagged controls were among the eight presumed authentic study cases. None of the three agency-labeled authentic examples was flagged. Within the study source alone the model flagged three of six labeled counterfeits and five of eight controls. That result gives little evidence of useful separation.

These 27 examples were excluded from fitting, calibration and selection. They were visible during earlier project experiments and have heterogeneous publication-level labels. Reliable evaluation needs new independently verified specimens of the same products in both classes, photographed under comparable conditions with separate lots and devices held out.

## How it works

The ensemble keeps V12's product identification fixed. It uses the [pair](pair_anomaly.md), [imprint](imprint_anomaly.md) and [surface](surface.md) measurements. Each branch has its own fitted logistic regression. The imprint branch evaluates competing references, including whether both photos can match opposite faces of the same product in their independent shortlists. The surface branch compares the faces to each other and to the predicted reference. Only the pair branch uses the original composite pair score. The later composite scores already include earlier models and are retained only for comparisons.

A learned softmax gate assigns three weights per pair. The selected gate uses the weaker central sharpness and contrast, sharpness difference, weaker imprint support and candidate margin, and the product ranking gap. It combines the branch logits and adds an intercept. On test controls imprint weights ranged from 27% to 72%. These weights describe the mixture and have no interpretation as confidence in authenticity.

### Fitting and selection

1. Keep the three upstream models fixed. Use their existing validation split as development data for the new stacker. Check that product IDs and exact consumer images are separate from training and test data and align the saved reports to the same photos and predicted products.
2. Partition the 141 validation products into six groups. Hold out every combination of two groups, fitting only on rows where neither product is held out. Score rows only when both products are held out. Average repeated predictions before selection. This separation applies to the new stacker. Earlier models used this validation set for tuning.
3. Use those [cross-fitted rows](../evaluation/screening/adaptive/val.csv) to choose a cutoff. Require fewer validation false alarms than either baseline (at most 15) and at least 95% random swap recall. Preserve the earlier selection objective, with four times the weight on lookalike detections as random detections. Break ties by lookalike count and then ROC AUC.
4. [Iteration 12](../evaluation/screening/adaptive/iterations.json) won. Five further configurations failed to improve the objective, ending the search after 17 of 20. Refit the selected stacker on all 663 development rows using the cross-fitted cutoff of 0.530905. [Freeze the model](../evaluation/screening/adaptive/selected.json) before scoring the test and published pairs. The refitted model's predictions on validation inputs can differ from the cross-fitted ones.

## Run locally

Use the existing V12 environment, reference gallery and local checkpoints. The CLI accepts the same [two tightly cropped photos](pill_authenticity.md) as the imprint screen. It preserves the top-level imprint result. Inspect `experimental_adaptive` for the ensemble score, weights, visual research label and comparison surface flag. The separate authenticity field remains `undetermined`.

```bash
.venv/bin/python -m pill_recognition.scripts.screen_adaptive --front front.jpg --back back.jpg
```

For a local smoke test, this matched test pair produced 0.17932 and no ensemble flag.

```bash
photos=pill_recognition/data/raw/ePillID_data/classification_data/fcn_mix_weight/dc_224
.venv/bin/python -m pill_recognition.scripts.screen_adaptive --front "$photos/138.jpg" --back "$photos/1419.jpg"
```

Reproduction requires the original ePillID splits, saved reports for all three branches and the [published data](dual_view.md). First runs rebuild any missing image feature caches.

```bash
.venv/bin/python -m pill_recognition.training.train_adaptive
.venv/bin/python -m pill_recognition.training.train_adaptive --evaluate
.venv/bin/python -m unittest discover -s tests
```
