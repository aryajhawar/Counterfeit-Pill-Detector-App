# Two-sided pill claim check

The research question here is whether two sides of a pill resemble the
claimed catalog product more than competing products. A matching appearance
cannot establish ingredients, authenticity or safety. A mismatch can also
arise from lighting, legitimate variation, an unfamiliar product or a model
error. No counterfeit detection accuracy is available from ePillID.

## Inputs and training

Use the existing ePillID splits, both faces for every reference, and local
V5, V7, V8 and V9 checkpoints. The downloaded Roboflow export is indexed
separately in [the dataset inventory](../../package_analysis/docs/datasets.md). It is excluded from
pill training. Paired ePillID consumer images share a product ID. They
may depict different physical tablets. The fixed gallery is shared across
splits and includes products seen when the V5 backbone was trained.

The new model retains the shared ResNet-18 encoder and learns a three-layer
convolutional network on aligned imprint differences, means and products.
The head combines this evidence with multi-scale features and evaluates both
front/back assignments. For each of 659 consumer training pairs, it learns
to rank the correct ID above four visually similar IDs mined from all 4,902
references. The loss combines all comparisons with an extra term for the
most confusing incorrect reference. There are 2,636 such negative comparisons.

The model scores the two V8 finalists. Validation selects how much evidence
to add to the V9 margin and which epoch to use. A zero weight keeps the
existing V9 ranking. The training command never loads the test pairs. Test
queries have previously been used to compare earlier models, so a separate
independent evaluation would be needed to establish generalization.

Run from the repository root. Retraining replaces the local
`pill_recognition/weights/pill_claim_verifier.pth` unless you supply a different `--output`.
The evaluation scripts read that checkpoint and write to `pill_recognition/evaluation/screening/`.

```bash
.venv/bin/python -m pill_recognition.training.train_claim_check
.venv/bin/python -m pill_recognition.scripts.evaluate_claim_check --split val
.venv/bin/python -m pill_recognition.scripts.evaluate_claim_check --split test
```

To compare a known catalog claim, use centered, black-padded 224 × 224 crops
in ePillID style. The script returns the top two IDs and an uncalibrated
ranking margin. Claims outside the gallery return an inconclusive result.

```bash
.venv/bin/python -m pill_recognition.scripts.check_pill \
  --front pill_recognition/data/raw/ePillID_data/classification_data/fcn_mix_weight/dc_224/138.jpg \
  --back pill_recognition/data/raw/ePillID_data/classification_data/fcn_mix_weight/dc_224/1419.jpg \
  --claim 00002-4463-30_B5155ACA
```

## How to interpret results

Top-1 measures the fraction of query pairs for which the model selects the
correct exact catalog ID. For each mismatch experiment, every photo pair is
checked twice after ranking, once against the true ID and once against a
different ID. A claim is flagged when it differs from the winning ID. The
450 decisions in each test condition come from the same 225 pairs.

- **Random** uses an incorrect ID drawn from the test products.
- **Lookalike** uses the nearest other test product according to the frozen V5 encoder.
- **Catalog lookalike** uses the nearest wrong V5 match among all 4,902 IDs.

Sensitivity here measures rejection of incorrect claims. Specificity measures
acceptance of correct claims. A visually identical counterfeit carrying the
correct product imprint could pass this check. The system has no evidence
about that failure rate.

## Local results

Training ran for ten epochs and selected epoch six with a weight of 0.01
for the learned score difference. The combined model matched V9 on
validation (209/221) and corrected one V9 error on test without losing a
previously correct prediction. The new CNN alone choosing between V8's two
finalists achieved 188/225 on the test split. Its benefit was as a small
addition to V9. A single changed decision provides weak evidence of improvement.

| Test | Correct | Accuracy |
|---|---:|---:|
| Exact ID, first choice | 201/225 | 89.33% |
| Exact ID, first five choices | 222/225 | 98.67% |
| Correct vs random claims | 426/450 | 94.67% |
| Correct vs nearest other test product | 422/450 | 93.78% |
| Correct vs nearest other gallery product | 418/450 | 92.89% |

In the last condition the system incorrectly flagged 24 correct claims
and missed 8 wrong claims. These results use the same 145 test product IDs
and 225 query pairs as earlier evaluations. See the [test summary](../evaluation/screening/pill_claim_test.json)
and [per-pair results](../evaluation/screening/pill_claim_test.csv).
