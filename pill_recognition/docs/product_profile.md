# CNN 1 product-specific anomaly detection

**The strongest result requires a reliable product claim.** Supplying the expected catalog ID cut matched-pair false flags from 21 to 10 and raised lookalike swap detections from 162 to 178. Real published counterfeits were much harder to detect. Keep this experiment separate from the primary imprint screen and multimodal fusion. A low deviation score cannot establish authenticity, ingredients or safety.

## Two different questions

* **Automatic** asks whether both photos fit the product V12 identified. This is directly comparable to the [previous imprint screen](imprint_anomaly.md).
* **Supplied** checks a specified product. The benchmark uses the front image's known catalog ID as a stand-in for an independently supplied claim. That adds information. In the two-photo version, one face always belongs to the claimed product, even in a swap. The single-photo version sees only the back, which may be from a different product. Its results do not establish performance on arbitrary single images.

### Catalog test

Each column below uses the same 225 matched pairs or the same 225 swaps. Each photo appears once per condition. The 145 test product IDs are disjoint from the 432 training and 141 validation IDs. Reference photos for all IDs remain available at inference. This project has evaluated these partitions before. A matched pair means matching product IDs, with no guarantee of physical specimen identity.

| Workflow | False flags on matched examples | Lookalike swaps detected | Random swaps detected |
|---|---:|---:|---:|
| Previous imprint | 21 (9.33%) | 162 (72.00%) | 223 (99.11%) |
| Automatic | 17 (7.56%) | 152 (67.56%) | 223 (99.11%) |
| Supplied ID, two views | 10 (4.44%) | 178 (79.11%) | 219 (97.33%) |
| Supplied ID, back only | 11 (4.89%) | 179 (79.56%) | 224 (99.56%) |

The two-view supplied-ID false-flag rate fell by 4.89 percentage points relative to the previous imprint screen, a 52.4% relative reduction. A paired bootstrap resampling 145 product groups 10,000 times gave a descriptive 95% interval of −8.85 to −0.91 percentage points for the change. The automatic difference was −1.78 points with an interval of −5.36 to +1.75. The automatic improvement is uncertain. These intervals describe repeated sampling from this test set and omit model selection and changes in hardware or image sources.

[Validation rows](../evaluation/screening/product/val.csv) · [Test rows](../evaluation/screening/product/test.csv) · [Metrics](../evaluation/screening/product/results.json) · [Coverage and bootstrap](../evaluation/screening/product/audit.json)

### Published examples

**Automatic comparison on the original 27 pairs.** The detector flagged 9/16 published counterfeits and 2/11 controls. The imprint baseline flagged 7/16 and 0/11. The [surface detector](surface.md) flagged 11/16 and 4/11. Relative to the imprint screen the new detector added example 12 and both Victoria detections but lost FDA example 20. False alarms were Friedman examples 08 and 11, both presumed authentic. All three agency controls went unflagged. See [individual automatic decisions](../evaluation/screening/product/published.csv). Prior exposure of these examples during project development limits interpretation.

**External references on the expanded inventory.** A separate audit used [eight local NLM RxImage records and two DEA comparison pairs](../evaluation/screening/product/references.csv). It scored 33 of 66 examples. We reserved two agency examples solely as references, excluded disputed CF6, and left 30 without an independent product reference. We used the study product name, source description and manually reviewed imprint families to route the examples. This exploratory audit depends on that mapping. It does not measure an end-to-end identification system.

| Reference family | Counterfeits flagged | Controls falsely flagged |
|---|---:|---:|
| Ortiz Viagra and Cialis | 0/12 | 0/2 |
| Green Coartem | 0/5 | 1/2 |
| FDA and Friedman, dp 30 | 1/2 | 0/1 |
| Cross-publication M30 and Xanax-style pairs | 5/8 | 1/1 presumed |
| Total | 6/27 | 2/6 |

For Ortiz the detector took the closest of three strengths for each brand because the inventory lists the brand only. This permits strength mismatches to pass. The RxImage and DEA matches are visual proxies, with possible regional, dose and formulation differences. No query was its own reference. A product was never assigned solely because it shared an active ingredient. The automatic and supplied sets overlap and must not be pooled. See the [complete routing and scores](../evaluation/screening/product/external.csv), [crop definitions](../scripts/evaluate_product_references.py) and [original publication audit](mixed_view.md).

**What failed.** Every one of the 17 single-sided counterfeits in this audit went unflagged. In the Ortiz study, the [previous image-only classifier](mixed_view.md) caught 11/12 and falsely flagged both controls. The new approach cleared both controls at the cost of missing every positive. A tablet can resemble its claimed product closely. The next test needs matched genuine lots and independently confirmed counterfeits of the same exact product, photographed with the same devices and split by lot and collection site.

## How it works

1. Reuse the frozen V5 ResNet-18 and the existing V12 registrations, stroke and OCR features. For each of 4,902 catalog products, compare each reference face with its reverse and four nearby **other** products. Texture, intermediate features and global similarity describe how distinctive that face is. These are reference profiles. One reference pair per ID cannot measure lot-to-lot variability.
2. Fit a shared logistic verifier on 1,318 matching and 18,267 competing reference-face comparisons. The 53 inputs combine 36 existing measurements with profile values and interactions. No published counterfeit labels enter fitting or threshold selection.
3. Score the better one-to-one face assignment. Combine weak reference support with evidence for a competing face. Give the worse side more weight. With only one image use its best reference side once. Automatic mode averages this anomaly score with the previous imprint score. Scores are uncalibrated visual deviations.
4. The [20 trials](../evaluation/screening/product/trials.json) crossed five regularization values and four conflict weights. Each mode had its own threshold and a 5% validation false-flag ceiling. Selection awarded three points per lookalike detection and one per random detection, subtracting six per false flag across all modes. [Trial 13](../evaluation/screening/product/selected.json) won with C = 0.1 and equal weight on weak support and conflict. The ceiling was exceeded on automatic test data. The test set and publications were scored only after model selection.

## Run locally

Use the [CNN 1 environment and local weights](../README.md) plus the original [imprint](imprint_anomaly.md) and [mixed-view](mixed_view.md) data. The external audit also needs the existing RxImage tree. The fitted verifier is saved as JSON. The local gallery cache key includes file metadata, so rebuild if the gallery moves or changes. Run from the repository root.

```bash
.venv/bin/python -m pill_recognition.training.train_product_profile
.venv/bin/python -m pill_recognition.scripts.evaluate_product_references
.venv/bin/python -m pill_recognition.scripts.report_product_profile
```

Use distinct, tightly cropped photos. For a supplied claim, replace the example ID with the exact pilltype_id from the reference gallery. Omitting the back is supported only with a supplied ID.

```bash
.venv/bin/python -m pill_recognition.scripts.screen_product --front front.jpg --back back.jpg
.venv/bin/python -m pill_recognition.scripts.screen_product --front front.jpg --back back.jpg --product 00002-4463-30_B5155ACA
.venv/bin/python -m pill_recognition.scripts.screen_product --front front.jpg --product 00002-4463-30_B5155ACA
```

All three paths return `authenticity: undetermined`. The detector remains opt-in.
