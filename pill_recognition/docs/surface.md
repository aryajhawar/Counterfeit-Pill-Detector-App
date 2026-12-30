# Surface texture and simulated defect screening

**Keep the [imprint screen](imprint_anomaly.md) as the primary research decision.** Surface comparison caught more published counterfeits and also raised more false alarms. Neither the image screen nor the simulated mark detector can determine what a pill contains, whether it is authentic or whether it is safe.

## Results

| Evaluation | Imprint baseline | Surface candidate |
|---|---:|---:|
| Validation lookalike swaps detected | 177/221 | 174/221 |
| Validation false alarms on matched pairs | 18/221 | 16/221 |
| Test lookalike swaps detected | 162/225 (72.00%) | 157/225 (69.78%) |
| Test random swaps detected | 223/225 | 223/225 |
| Test false alarms on matched pairs | 21/225 | 25/225 |
| Test balanced accuracy for matched pairs and swaps | 88.11% | 86.67% |
| After balancing file size and border brightness | 87.69% | 85.42% |
| Published counterfeits flagged | 7/16 | 11/16 |
| Published authentic or presumed authentic controls flagged | 0/11 | 4/11 |

The [test controls](../evaluation/screening/surface/test.json) show eight newly detected lookalike swaps and thirteen lost detections. Fifty-six of the missed swaps looked consistent and twelve were inconclusive. The [control design and shortcut audit](pair_anomaly.md#controls-and-limitations) reuse images across conditions. These tests measure visual consistency at a fixed product prediction. They do not measure verified counterfeit detection.

### Where the published results changed

The [27 published pairs](../evaluation/screening/surface/published.json) stayed out of fitting, threshold selection and model choice. Earlier project experiments have used them. Their labels come from heterogeneous publications with different cameras, crops and processing.

- Newly flagged counterfeits were `example_06`, `example_12`, `ct_202603_y`, `vic_sep` and `vic_feb`. The candidate lost `example_07`. Three labeled counterfeits looked consistent and two were inconclusive.
- Four of eight presumed authentic study controls triggered flags. None of the three agency-labeled authentic controls triggered flags. Overall, four controls looked consistent and three were inconclusive.
- Counting every unflagged example as negative for this comparison only, both screens agreed with 18 of 27 labels. The increase in detections came with an equal increase in false flags. No published pair triggered the separate mark check.

## Run locally

Use the existing V12, pair and imprint checkpoints, ePillID reference gallery and repository environment. Run from the repository root.

```bash
.venv/bin/python -m pill_recognition.scripts.screen_surface --front front.jpg --back back.jpg
```

Use two tight, centered, in-focus crops of opposite sides of a single pill under consistent lighting. The top-level fields retain the [imprint decision](imprint_anomaly.md). An independent `experimental_surface` object contains the surface candidate score, its threshold, the worst face's reference mismatch logit and mark diagnostics. The two scores use different scales. Neither is a probability of counterfeiting. The authenticity and defect statuses remain undetermined.

This validation example reproduces a disagreement on a deliberately mismatched pair.

```bash
photos=pill_recognition/data/raw/ePillID_data/classification_data/fcn_mix_weight/dc_224
.venv/bin/python -m pill_recognition.scripts.screen_surface --front "$photos/2082.jpg" --back "$photos/4072.jpg"
```

The imprint score is 0.35188 (unflagged). The surface candidate scores 0.43629, above its cutoff of 0.41330. Neither face triggers mark review.

## Method and stopping rule

1. Remove black padding, align the long axis and sample the central 56% of width and 50% of height. This reduces border influence but omits edge chips and can include imprints, score lines and glare. There is no physical measurement scale.
2. Compare coating color and variation in both halves, five spatial frequency bands, rotation-invariant local binary patterns and gradient direction coherence. Pool means and standard deviations from three frozen ResNet-18 layers in both color and local contrast views.
3. Fit logistic regression models on the existing 659 matched training pairs and 1,318 cross-product swaps. Compare the faces with each other and with the predicted product's references. For the latter, consider both orientations and take the lower of the two worst-face mismatch scores.
4. Use the previous validation objective with four times as much weight on detecting lookalikes as on random swaps, at least 95% random detection and at most 18 false flags. Monitor the prior screen as the incumbent and stop after five rounds without an improvement once twelve trials have run, with a maximum of twenty.
5. None of the [12 configurations](../evaluation/screening/surface/iterations.json) beat the prior screen on that objective. Iteration 7 was the strongest surface candidate. After validation scaling it combined the imprint score with the worst-face score at weights 1 and 0.35. The [saved parameters](../evaluation/screening/surface/selected.json) are for this experimental comparison. The prior model remains unchanged.

## Simulated marks

A separate classifier learned from 1,318 unaltered training interiors and 1,318 simulated changes. These are image perturbations without physical defect labels. The mark review threshold is the 95th percentile of maximum per-pair mark scores on unmodified validation pairs. It plays no role in iteration 7's main score.

| Test input | Pairs flagged | New flags versus unmodified |
|---|---:|---:|
| Unmodified matched pairs | 13/225 | — |
| Simulated spots | 86/225 | 73 |
| Simulated abrasion | 38/225 | 26 |
| Simulated irregular line | 41/225 | 31 |

Each simulation modifies one face and retains the opposite photograph. The probes use different seeds from training but the same generators. They indicate limited sensitivity even to the modeled changes. A production defect study needs independent specimen and defect records, fixed magnification, repeat captures across phones and lighting, and held-out lots containing both affected and unaffected examples.

## Reproduce

```bash
.venv/bin/python -m pill_recognition.training.train_surface
.venv/bin/python -m pill_recognition.training.train_surface --evaluate
.venv/bin/python -m unittest discover -s tests
```

The trainer checks product and image separation and the original [imprint reports](../evaluation/screening/imprint_anomaly/). Evaluation needs the local [dual-view pairs](dual_view.md). The [validation rows](../evaluation/screening/surface/val.csv) and [test rows](../evaluation/screening/surface/test.csv) preserve both flags. Derived features are cached locally. Simulated images are generated in memory.
