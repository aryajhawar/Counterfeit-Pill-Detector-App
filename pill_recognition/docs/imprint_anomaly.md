# Imprint checks after pill identification

The imprint screen keeps V12's predicted product and the [previous pair screen](pair_anomaly.md). It asks whether one photo has stronger imprint evidence for a different reference face, or whether the predicted reference explains the photos poorly. It cannot check ingredients, provenance or safety.

## Results

**The imprint check flagged 7 of 16 published counterfeit examples.** Five of those 16 were labeled real-looking and four were inconclusive. This is a visual research screen. It cannot establish authenticity.

| Evaluation | Previous screen | With imprint checks |
|---|---:|---:|
| Validation lookalike swaps detected | 144/221 | 177/221 |
| Test lookalike swaps detected | 137/225 (60.89%) | 162/225 (72.00%) |
| Test random swaps detected | 223/225 | 223/225 |
| Test false flags on matched pairs | 22/225 | 21/225 |
| Test balanced accuracy on swaps and matches | 85.11% | 88.11% |
| After balancing file size and border brightness | 84.74% | 87.69% |
| Published examples labeled counterfeit flagged | 5/16 | 7/16 |
| Published authentic or presumed authentic examples flagged | 1/11 | 0/11 |

On the [test controls](../evaluation/screening/imprint_anomaly/test.json), the new screen caught 33 previously missed lookalike swaps and lost eight previous detections. Among the 63 missed lookalikes, 53 appeared consistent and ten had ambiguous IDs. The [shortcut audit](pair_anomaly.md#controls-and-limitations) adjusts for two specific cues. Other collection or processing shortcuts may remain.

On the [published pairs](../evaluation/screening/imprint_anomaly/published.json), new detections were `example_05`, `example_07`, `example_14`, `example_20` and `ct_202504`. Two previous detections became inconclusive (`example_06` and `vic_feb`), and `vic_sep` became real-looking. Five of eleven published controls were inconclusive. These examples were excluded from fitting and selection. The controls include eight presumed authentic study examples and three agency-labeled authentic examples.

The training split supplied 1,318 positive face comparisons and 18,267 competing comparisons. [Iteration 10](../evaluation/screening/imprint_anomaly/iterations.json) won the lookalike-weighted validation objective with 18 false flags and 220 random swaps detected. It weights the strongest conflict from the full verifier twice as much as the baseline after scaling. The anomaly cutoff was fixed at 0.411424 before testing. Five further candidates failed to improve the objective, ending selection at 15 of 20. Balanced accuracy in the table uses the previous screen's equal weighting of the two swap types for comparability.

## Run on a pair

From the repository root, use the existing V12 environment, ePillID reference gallery, checkpoints and fitted anomaly models.

```bash
.venv/bin/python -m pill_recognition.scripts.screen_imprint --front front.jpg --back back.jpg
```

Use two focused, tightly cropped photographs of opposite sides of one pill on a dark background. The CLI applies the same [input checks](pill_authenticity.md) as the previous screen. Each face's support score measures evidence for the assigned reference face. Higher values indicate a closer visual match. The alternative ID and best support describe a separate single-face search. The best alternative can agree with the original identification. An imprint can also be shared by more than one product.

The anomaly score and the support scores are uncalibrated. A score above or equal to the cutoff gives the research label `counterfeit_suspected`. An unflagged pair is `inconclusive` if identification is ambiguous and `real_looking` otherwise. The authenticity field always reads `undetermined`. Never use a visual match to decide that a pill is safe.

### Reproduce one newly detected validation swap

```bash
photos=pill_recognition/data/raw/ePillID_data/classification_data/fcn_mix_weight/dc_224
.venv/bin/python -m pill_recognition.scripts.screen_imprint --front "$photos/3415.jpg" --back "$photos/778.jpg"
```

V12 chose the front photo's product. The front supported this choice, while the back scored −0.35 against that reference and +1.73 against another product. The alternative product was also different from the actual back's product. The imprint check flagged the disagreement at 0.41314, just above cutoff. This example illustrates that detecting a mismatch does not require identifying the other product correctly.

## How the comparison works

1. Search 9,804 gallery faces separately for each photo. Retrieve ten candidates by ResNet similarity and five additional candidates by character layout and visual similarity. Also evaluate both faces of the product V12 identified.
2. Compare OCR activations for 36 characters using four orientations, three scales and nine translations. Measure missing and extra character evidence, conflicting characters in the same position and missing or extra strokes on a registered four-by-four grid. These are soft image comparisons. They do not certify a text transcription.
3. Fit separate logistic regressions on character features, broader imprint features and the full feature set including multiscale CNN similarity. For each training photo use its catalog side as positive and retrieved faces of other products as negatives. Exclude the other side of its own product from negatives.
4. Compare the two possible assignments to opposite sides of the identified product. Measure the loss of support relative to the strongest independent candidate. A competitor with weak absolute support receives less weight in the conflict score.
5. Combine the previous score with different imprint signals. Scale each signal using validation percentiles. Require at least 95% random swap detection and no more false flags on matched validation pairs than the previous model, capped at 10%. Give missed lookalike swaps four times the weight of missed random swaps. Balance the two mismatch types together against matched pairs. Stop after five rounds without improvement once at least twelve candidates have run, or after twenty candidates.

## Reproduction

```bash
.venv/bin/python -m pill_recognition.training.train_imprint_anomaly
.venv/bin/python -m pill_recognition.training.train_imprint_anomaly --evaluate
.venv/bin/python -m unittest discover -s tests
```

The trainer uses the saved [baseline reports](../evaluation/screening/anomaly/) for fixed products, input paths and baseline scores. The [published comparison](../evaluation/screening/imprint_anomaly/published.json) requires the [dual-view data](dual_view.md). The training command fits on ePillID training faces and selects the fusion and cutoff on validation. The evaluation command loads the [frozen winner](../evaluation/screening/imprint_anomaly/selected.json). The [validation rows](../evaluation/screening/imprint_anomaly/val.csv) and [test rows](../evaluation/screening/imprint_anomaly/test.csv) include previous and new flags for direct comparison.

The original ePillID controls mix sides from different products and reuse each photo once per condition. They have no specimen-level authenticity ground truth. Unflagged ambiguous pairs count as misses on swapped pairs. Test controls and published examples have been seen in previous project evaluations. The published examples are small, heterogeneous and labeled at publication level. Reserve new independently verified lots and phones for evaluating actual counterfeit detection.
