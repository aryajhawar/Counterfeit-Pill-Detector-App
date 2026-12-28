# Screening two pill photos with V12

V12 can compare front and back photographs to 4,902 ePillID references. The current model leaves authenticity **undetermined**. A visual match cannot establish what a tablet contains or whether it is safe. [DEA laboratory findings](https://www.dea.gov/counterfeit-pills) include counterfeits that looked identical to approved medicines.

The separate [public photo pilot](published_pills.md) matched 4 of 6 agency labels. It did not establish verified counterfeit accuracy.

## Run the local model

Run from the repository root with the existing environment, V12 checkpoints and ePillID gallery. This example uses one validation pair.

```bash
photos=pill_recognition/data/raw/ePillID_data/classification_data/fcn_mix_weight/dc_224
.venv/bin/python -m pill_recognition.scripts.screen_pill \
  --front "$photos/2347.jpg" --back "$photos/3683.jpg"
```

For your own photos, tightly crop one face per picture, center the pill on a dark background and keep the imprint in focus. The loader applies orientation and pads to a 224-pixel square. It rejects exact duplicate views, very flat crops, animated images and sizes below 96 pixels per side or over 32 MP. It cannot check that both photos depict opposite faces of one specimen. V12 stores derived features locally under `pill_recognition/weights/`.

To compare against an expected product, add `--claim 00006-0277-54_16160B30` or another exact gallery ID. The claim never changes the ranking. Without a claim, the model can only compare to the closest known product. A product outside the catalog can resemble a known one.

| Visual result | Interpretation |
|---|---|
| `visual_match` | The closest product cleared the ranking and discrepancy checks. |
| `review` | The claimed product differs or the views agree poorly with the closest reference. |
| `inconclusive` | The two leading products scored too closely or the claimed ID is unknown. |

The ranking gap and discrepancy are model scores. Neither is a probability of counterfeiting.

## What ePillID can test

In `pill_recognition/data/raw/ePillID_data/all_labels.csv`, the label is the product ID. The reference flag distinguishes reference and consumer photos. The 9,804 reference photos provide one pair per product. The preparation script pairs consumer views by product and filename order. Of 3,728 consumer images, 1,105 pairs are usable and 1,518 photos remain unpaired. There are no independent authenticity records or physical specimen IDs.

To rebuild the visual screen, run `.venv/bin/python -m pill_recognition.training.train_visual_screen`. The command saves `pill_recognition/weights/pill_visual_screen.pth` and [evaluation files](../evaluation/screening/v12_screen.json). The V12 model stays frozen. The new regularized linear classifier compares both face assignments using multiscale image features, print, color and geometric agreement. Training uses 659 product-matched pairs and 3,954 comparisons to similar wrong products. The validation set determines the bottom 10% ranking-gap and top 5% discrepancy cutoffs. These are exploratory choices. Consumer product IDs are disjoint across splits.

| Evaluation | Pairs | Visual match | Review | Inconclusive |
|---|---:|---:|---:|---:|
| Validation | 221 | 186 | 12 | 23 |
| Test | 225 | 193 | 8 | 24 |
| Mixed-product stress test | 32 | 5 | 18 | 9 |

V12 identified 206 of 225 test products correctly. Four of the 193 visual matches had the wrong product ID. The stress test deliberately paired a front with a different product's back from the test set. Five such pairs passed. No counterfeit detection accuracy, sensitivity or specificity can be estimated from these comparisons.

## Training on verified samples

Copy the [blank manifest](../data/annotations/pill_authenticity_template.csv) to a private data folder. Use one row per independently verified physical sample.

| Field | Meaning |
|---|---|
| `sample_id` | Unique physical pill ID |
| `group_id` | Shared batch or collection group kept within a single split |
| `product_id` | Product represented or claimed, for auditing |
| `front_path`, `back_path` | Two different photos of that sample, absolute or relative to the CSV |
| `label` | `genuine` or `counterfeit` |
| `verification_source`, `verification_id` | Independent source and traceable evidence record, such as a laboratory report |
| `split` | `train`, `val` or `test`, each containing both classes |

Check records manually before training. The trainer checks fields, duplicated sample IDs, identical normalized photos, and cross-split group and record reuse. It cannot validate the records themselves or detect every near-duplicate. Include both classes for the same products and use comparable capture conditions so the model cannot rely on product or camera differences alone. Keep unrelated test batches aside.

```bash
.venv/bin/python -m pill_recognition.training.train_authenticity --manifest pill_recognition/data/raw/verified/pairs.csv
.venv/bin/python -m pill_recognition.scripts.screen_pill --front front.jpg --back back.jpg \
  --auth-checkpoint pill_recognition/weights/pill_authenticity.pth
```

Only the two views enter V12. A separate classifier learns from the two strongest reference comparisons and the ranking gap. The trainer selects a threshold by validation balanced accuracy and declines to export if validation shows no separation. The JSON next to the checkpoint reports raw binary metrics with counterfeit as positive, plus decision counts and coverage after abstention for unclaimed pairs. Ambiguous comparisons remain undetermined. A review flag blocks a genuine prediction. Only use outputs for research. No verified classifier was fitted from ePillID.
