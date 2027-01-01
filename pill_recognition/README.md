# CNN 1 · Pill recognition

Use this workflow for front and back photos of individual pills. Run commands from the [repository root](../README.md) after installation.

| Folder | Contents |
|---|---|
| [data](data/) | PyTorch dataset loader, annotations and local photos |
| [models](models/) | ResNet encoder, imprint networks and comparators |
| [training](training/) | Trainers, feature extraction and validation |
| [scripts](scripts/) | Data preparation, evaluation and screening |
| [weights](weights/) | Local checkpoints and feature cache |
| [evaluation](evaluation/) | Product rankings and screening reports |
| [tests](tests/) | Model and dataset regression tests |

[Dataset setup](#dataset-setup) · [V12](#v12-print-and-color-comparison) · [Published photo pilot](docs/published_pills.md) · [Packaging CNN](../package_analysis/)

## Additional reference views

The [RxImage experiment](docs/rx_rank.md) covers the new datasets, 20 ranking trials and the experimental identification command. V12 remains the default at 91.56% top-1 test accuracy.

## Adaptive ensemble experiment

The [product-specific detector](docs/product_profile.md) compares one or two photos with a supplied product, or checks V12’s predicted product using two photos. Automatic screening flagged 9/16 published counterfeits and 2/11 controls. In the separate external-reference audit it missed all 17 single-sided counterfeits. See [all 20 trials](evaluation/screening/product/trials.json).

The [adaptive ensemble](docs/adaptive.md) learns separate weights for pair, imprint and surface evidence on each photo pair. It caught 154 of 225 lookalike swaps and flagged 21 matched pairs. The imprint screen remains the primary research decision.

## Experimental surface comparison

The [surface and simulated mark study](docs/surface.md) flagged 11 of 16 published counterfeit examples and 4 of 11 comparison controls. Lookalike detection fell to 157 of 225. The imprint screen remains the primary visual check.

## Imprint checks after identification

The [imprint screen](docs/imprint_anomaly.md) independently compares each face with other products. It flagged 162 of 225 lookalike swaps and 7 of 16 published counterfeit examples. Five published counterfeits looked consistent. Authenticity remains undetermined.

## Anomaly detection after identification

The [front and back anomaly screen](docs/pair_anomaly.md) compares the photos with each other and with V12's best reference. It reports visual inconsistencies, ambiguous IDs and close matches. The [evaluation](evaluation/screening/anomaly/test.json) shows 85.11% balanced accuracy on constructed mismatches and matched pairs. Only 5 of 16 published counterfeit examples were flagged. Authenticity remains undetermined.

## Dual-view ResNet-18 pilot

The [mixed-view pilot](docs/mixed_view.md) consolidated 66 published examples, including single faces. After 20 trials the selected model flagged both genuine controls in the Brazilian study and all three US agency controls. See the [source inventory](evaluation/screening/mixed_view/combined.csv) and [validation trials](evaluation/screening/mixed_view/trials.csv).

The [two-photo research classifier](docs/dual_view.md) reused the trained V5 encoder and fit a new head on 18 published pairs. It agreed with 2 of 6 agency labels. Verified phone-photo accuracy remains unknown.

## Two-sided pill screening experiment

The [V12 two-photo guide](docs/pill_authenticity.md) covers screening with
or without a claimed ID and training a separate classifier on verified
samples. The current ePillID screen leaves authenticity undetermined.

```bash
python -m pill_recognition.scripts.screen_pill --front front.jpg --back back.jpg
```

The [training and evaluation guide](docs/pill_claim_check.md) describes
the convolutional imprint verifier, how to run a pair of photos, and how to
interpret the wrong-product controls. This experiment measures product
identification and visual mismatches. Confirmed counterfeit detection
requires separate ground truth.

The [dataset inventory](../package_analysis/docs/datasets.md) lists the sources, the Roboflow
COCO export and its duplication checks. Packaging images are kept separate
from the pill training pipeline.

## Dataset Setup

Download the ePillID dataset from its official release page:

https://github.com/usuyama/ePillID-benchmark/releases

Extract the dataset into the following directory:

```text
pill_recognition/data/raw/ePillID_data/
```

The raw datasets and generated processed datasets are excluded
from Git version control.

## Data Preparation Pipeline

Run the following commands from the project root.

### 1. Inspect the Dataset

```bash
python -m pill_recognition.scripts.inspect_dataset
```

Examines available images, metadata, dataset dimensions, and
missing values.

### 2. Preprocess the Dataset

```bash
python -m pill_recognition.scripts.preprocess_data
```

Validates image paths, creates an image manifest, organizes
reference pairs, and examines the original dataset folds.

### 3. Generate Dataset Splits

```bash
python -m pill_recognition.scripts.create_splits
```

Creates training, validation, and testing datasets while
checking for overlapping pill types and duplicate image paths
across folds.

### 4. Construct Front and Back Pairs

```bash
python -m pill_recognition.scripts.create_pairs
```

Pairs front and back images with matching pill type identifiers
and preserves unpaired photographs for supplementary training.

### 5. Test PyTorch Data Loading

```bash
python -m pill_recognition.scripts.test_dataloader
python -m pill_recognition.scripts.test_paired_dataloader
```

Verifies image transformations, tensor dimensions, labels,
and batch loading.

### 6. Visualize the Prepared Dataset

```bash
python -m pill_recognition.scripts.visualize_batch
```

Displays standalone pill photographs alongside paired front
and back images for visual validation.

## Model Architecture

The shared ResNet-18 produces a normalized 512-dimensional embedding
for each side. V5 averages the two cosine similarities for each possible
front/back assignment and keeps the better assignment. V6 adds a second
matching stage. The V12 screen checks both views against the closest reference.

```mermaid
flowchart TD
    A[Front Image] --> C[Shared ResNet-18]
    B[Back Image] --> C
    C --> D[Front Features]
    C --> E[Back Features]
    D --> F[Combined Pill Representation]
    E --> F
    F --> G[Full gallery search]
    G --> K[V12 imprint, shape and color comparison]
    K --> H[Reference discrepancy and ranking gap]
    H --> I[Uncertainty-Aware Screening Result]
```

Unpaired images will also be used as supplementary training data to
improve the shared CNN's ability to extract meaningful visual features.

## Dataset

The initial model development uses the ePillID benchmark, a
fine-grained pill identification dataset containing professionally
captured reference images and consumer photographs.

### Dataset Overview

| Category | Quantity |
|---|---:|
| Labeled images | 13,532 |
| Unique pill types | 4,902 |
| Reference images | 9,804 |
| Consumer images | 3,728 |
| Consumer pill types | 960 |

### Consumer Dataset Splits

| Dataset | Images | Pill Types | Paired Observations | Unpaired Images |
|---|---:|---:|---:|---:|
| Training | 2,238 | 576 | 659 | 920 |
| Validation | 745 | 192 | 221 | 303 |
| Testing | 745 | 192 | 225 | 295 |
| Total | 3,728 | 960 | 1,105 | 1,518 |

The consumer datasets are separated by pill identity to prevent
overlapping medication types across training, validation, and
testing sets.

Front and back photographs are paired using shared pill type
identifiers. These pairs represent the same medication type,
but are not necessarily photographs of the same physical tablet.

### Dataset Limitations

ePillID is a pill identification dataset, not a confirmed
counterfeit medication dataset.

Additional verified reference samples, mismatched medications,
experimental controls, and confirmed counterfeit samples will be
needed to develop and evaluate counterfeit screening functionality.

## Compare V5 and V6

Run from the repository root with the prepared ePillID data and
`pill_recognition/weights/pill_cnn_metric_v5.pth`. The encoder checkpoint is local and
excluded from Git. Both models use the same weights. This command reads
the checkpoint without retraining or replacing it.

```bash
conda activate pill-detector
python -m pill_recognition.scripts.evaluate_pill_v6 \
    --gallery-csv pill_recognition/data/processed/reference_gallery.csv \
    --val-pairs-csv pill_recognition/data/processed/val_pairs.csv
```

The paths above are the defaults. Append
`--test-pairs-csv pill_recognition/data/processed/test_pairs.csv` to evaluate a fixed model
on the test pairs in the same run. Each run writes predictions, exact
target ranks, and the V6 shortlist's first five IDs to
`pill_recognition/evaluation/pill_v6_<pairs file stem>_results.csv`.

V6 compares the top 12 IDs from the full gallery. For each candidate it
matches both sides at two resolutions, checking translations, scales and
quarter turns. It combines local gradient correlation with V5 similarity,
downweighting common gallery features and differences in shape and color.
Both assignments remain possible. Ranks below the shortlist stay unchanged.
The matching rules use the centered, black-padded 224 × 224 ePillID crops.
Extra CPU work is required per pair. Use `--workers` to set the thread count.

Run the synthetic checks with `python -m unittest discover -s tests -p test_pill_matcher_v6.py`.

### Measured exact-ID retrieval

| Consumer split | Pairs | V5 Top-1 | V6 Top-1 | V5 Top-5 | V6 Top-5 |
|---|---:|---:|---:|---:|---:|
| Validation | 221 | 70.59% | 90.95% | 95.02% | 98.64% |
| Test | 225 | 67.56% | 80.44% | 95.11% | 96.44% |

Each pair counts once. The 221 validation pairs cover 141 IDs and the
225 test pairs cover 145 IDs. Both runs searched the same 4,902 IDs.
Consumer IDs are disjoint across splits. V5 training used reference
photos from the full catalog, including IDs evaluated here.
The V6 scoring rules were tuned on validation and then fixed for test.
Use the test result to estimate performance on held-out consumer photos.
These metrics measure identification only. They do not measure counterfeit detection.

The measured V5 encoder checkpoint has SHA-256
`7abec3af463d473fb7de0936530cf047ef3f6b114dfd25cdd24a6b188ca53e55`.
Retraining V5 may produce different rankings.

## V7 training and evaluation

V7 freezes the V5 encoder. It pools the interiors of ResNet layers 2 and 3
and keeps layer 4's global embedding. Each consumer pair retrieves 12 IDs
from the full gallery with the layer 4 vectors. For every possible side match,
V7 aligns imprint gradients and passes the aligned patches through a small
convolutional network. It learns visual correspondence without reading text.
A second trainable network uses the three scales of ResNet similarity,
gallery statistics, shape, color and alignment scores. These two networks
adjust the V6 scores before choosing the best one-to-one assignment.

With the saved weights, run either command from the repository root.

```bash
conda activate pill-detector
python -m pill_recognition.scripts.evaluate_pill_v7
python -m pill_recognition.scripts.evaluate_pill_v7 --pairs-csv pill_recognition/data/processed/test_pairs.csv
```

The evaluator requires both `pill_recognition/weights/pill_cnn_metric_v5.pth` and
`pill_recognition/weights/pill_matcher_v7.pth`. It checks that the encoder matches the one
used for training. Predictions are in `pill_recognition/evaluation/pill_v7_<pairs file stem>_results.csv`.
The first run caches features under `pill_recognition/weights/v7_cache/`. The cache can be
regenerated from the prepared data and encoder. Checkpoints and cache
files are excluded from Git.

To train a fresh model while keeping the measured checkpoint intact, run

```bash
python -m pill_recognition.training.train_pill_v7 --output pill_recognition/weights/v7_retrain.pth
python -m pill_recognition.scripts.evaluate_pill_v7 --checkpoint pill_recognition/weights/v7_retrain.pth --output-dir pill_recognition/evaluation/retrain
python -m unittest discover -s tests -v
```

Training uses the correct reference and the four closest **different**
IDs for each of 659 training pairs. The loss combines ranking over all five
IDs with supervision on each known side. Only training inserts the target.
During evaluation an ID outside the first 12 retains its original rank.
The trainer uses validation Top-1, then Top-5, then shortlist loss to select
the epoch and score weight. The score weight is shared across all queries.

The selected checkpoint uses a score weight of 0.015. It was selected
before evaluating V7 on the test split. All 4,902 gallery IDs were eligible.

| Split | V7 Top-1 | V7 Top-5 |
|---|---:|---:|
| Validation | 92.76% (205/221) | 99.10% (219/221) |
| Test | 84.89% (191/225) | 96.00% (216/225) |

V7 corrected 14 V6 test misses and introduced 4 new Top-1 misses.
V6 returned one more correct answer in its top five. Of the 34 V7
Top-1 misses, 25 ranked second through fifth, 4 ranked sixth through
twelfth, and 5 fell outside the initial shortlist. The 90% test Top-1
goal requires at least 203 correct pairs.

| Training run | Best epoch | Validation Top-1 | Validation Top-5 |
|---|---:|---:|---:|
| Paired, 15 epochs (selected) | 11 | 205/221 | 219/221 |
| Paired, strong augmentation, 24 epochs | 2 | 204/221 | 218/221 |
| Paired and 920 unpaired images, light augmentation, 18 epochs | 11 | 203/221 | 219/221 |

The two experimental checkpoints have suffixes `_aug` and `_all`.
Use `--augmentation strong --epochs 24` or
`--augmentation light --epochs 18 --unpaired-csv pill_recognition/data/processed/train_unpaired.csv`
with a separate output path to repeat those runs.

## V8 character recognition

V8 adds a character detector for digits 0–9 and uppercase letters A–Z.
It scores each character at each location in the image. The detector
processes five image sizes and four query orientations. A coarse search
of all 4,902 reference pairs adds three IDs to the 12 visual candidates.
The detailed comparison searches for one translation and zoom per side
that aligns the entire sequence of character maps. This preserves
differences in character position and repeated digits. The best one-to-one
assignment combines these scores with V7.

Run from the repository root in the `pill-detector` environment.

```bash
python -m pill_recognition.scripts.evaluate_pill_v8
python -m pill_recognition.scripts.evaluate_pill_v8 --pairs-csv pill_recognition/data/processed/test_pairs.csv
```

The evaluator needs the V5 encoder, the selected V7 checkpoint and
`pill_recognition/weights/imprint_ocr_v8_final.pth`. The first run builds caches under
`pill_recognition/weights/v7_cache/`. The results in `pill_recognition/evaluation/pill_v8_<pairs file stem>_results.csv`
include the predicted IDs, target ranks, first five suggestions and
tentative OCR readings in the winning orientation. A slash separates
estimated text rows. Empty readings mean no character passed the display
threshold. Matching uses the full character maps, including uncertainty.
The score gap is a ranking margin, not a probability.

### V8 exact-ID results

| Split | V7 Top-1 | V8 Top-1 | V7 Top-5 | V8 Top-5 |
|---|---:|---:|---:|---:|
| Validation | 92.76% | 94.57% (209/221) | 99.10% | 99.10% (219/221) |
| Test | 84.89% | 86.22% (194/225) | 96.00% | 98.67% (222/225) |

V8 settings were chosen on validation before testing. On the same test
pairs used for earlier versions, V8 corrected eight V7 misses and lost
five previously correct matches. Three corrections came from outside
the original 12 candidates. The correct ID ranked second on 21 of the
31 remaining misses. Six misses involved two distinct IDs with the same
prefix before the underscore. Scoring still requires the full ID.

### OCR training

The input CSVs have no transcribed imprints. Training used 182,400
synthetic patches rendered with local fonts, including ink, simulated
relief, blur, lighting changes and noise. The second stage added harder
pill edges and blank surfaces. To retrain both stages, run

```bash
python -m pill_recognition.training.train_imprint_v8
python -m pill_recognition.training.train_imprint_v8 --init pill_recognition/weights/imprint_ocr_v8.pth --steps 1600 --output pill_recognition/weights/imprint_ocr_v8_final.pth
```

These commands replace the local OCR checkpoints. Installed fonts can
affect retraining. The retrieval results measure exact pill ID accuracy.
The dataset cannot establish transcription accuracy on real pills or
counterfeit detection accuracy.

## V9 comparison of the top two candidates

V9 keeps the V8 shortlist and uses a second character detector to compare
the two leading IDs. It aligns both pill faces, highlights regions where
the reference imprints differ and scores which reference better matches
the query. Only the first two predictions can trade places.

`pill_recognition/data/annotations/train_imprints_v9.csv` contains 401 partial transcriptions
from 326 real training photographs across 199 IDs. These are AI annotations
from visual inspection, with approximate positions and no independent human
review. The labels favor digits. Center coordinates refer to the original
image. Spacing and character height are percentages of the square image
size. Rotation is in counterclockwise quarter turns to make the line upright.
Unlabeled areas are ignored. The OCR split reserves 62 regions by ID for
checkpoint selection and uses 339 for fine-tuning alongside synthetic replay.
None of the annotated IDs occur in the validation or test query pairs.

With the V5, V7 and V8 weights above and the processed splits available,
the first two commands train and replace the local V9 checkpoints. Skip
them to evaluate existing weights. Run from the repository root.

```bash
python -m pill_recognition.training.train_imprint_v9
python -m pill_recognition.training.train_pill_v9
python -m pill_recognition.scripts.evaluate_pill_v9
python -m pill_recognition.scripts.evaluate_pill_v9 --pairs-csv pill_recognition/data/processed/test_pairs.csv
```

The comparator learned from 2,636 comparisons between each training pair's
true ID and four visually similar incorrect IDs. Validation selected epoch
7 and weight 0.03. A negative value of `margin_for_v8_winner` in the output
CSV means the comparator reversed the top two. The margin is uncalibrated.
The local files `pill_recognition/weights/imprint_ocr_v9.pth` and `pill_recognition/weights/pill_comparator_v9.pth`
are excluded from version control.

| Split | V8 Top-1 | V9 Top-1 | V9 Top-5 | Corrected | Lost |
|---|---:|---:|---:|---:|---:|
| Validation | 209/221 | 94.57% (209/221) | 99.10% (219/221) | 6 | 6 |
| Test | 194/225 | 88.89% (200/225) | 98.67% (222/225) | 11 | 5 |

These are exact catalog ID matches on the same splits used for previous
versions. The correct test ID ranked second 15 times and outside the top
two 10 times. Exceeding 90% requires at least 203 correct matches out of 225.

## V10 pill identification

V10 keeps the existing ResNet and gallery search. It uses both the synthetic
V8 character detector and the V9 detector fine-tuned on real pill photos.
For each of the six leading candidates, it aligns the character maps across
four orientations, small rotations, shifts and scales. A shared CNN scores
local stroke differences on both faces. The final ranking combines these
scores, peak character agreement, the V8 scores and the previous
[claim verifier](docs/pill_claim_check.md). Both face assignments are allowed.

Training uses 659 ePillID pairs with four hard negatives per pair. The loss
combines product ranking and supervision for each known side. Validation
selects the epoch and score weights by Top-1, breaking ties with cross-entropy
on queries whose target is among the six candidates. Every query counts toward
Top-1. The training command does not load test pairs.

Use the existing V5, V7, V8, V9 and claim verifier checkpoints. If the
verifier is missing, run `python -m pill_recognition.training.train_claim_check` first.
The first command below replaces `pill_recognition/weights/pill_matcher_v10.pth`. Skip it
to evaluate the saved weights. The evaluator writes per-pair predictions,
ranks, top five IDs and uncalibrated score gaps to `pill_recognition/evaluation/`.

```bash
python -m pill_recognition.training.train_pill_v10
python -m pill_recognition.scripts.evaluate_pill_v10
python -m pill_recognition.scripts.evaluate_pill_v10 --pairs-csv pill_recognition/data/processed/test_pairs.csv
```

For a single pair, add `--v10` to the [photo check command](docs/pill_claim_check.md).
The default continues to use the earlier verifier.

Of 12 epochs, validation selected epoch 1 with a V8 blend of 0.75, peak
agreement weight of 1.6 and CNN weight of 0.04. The gallery contains 4,902
IDs. The previous column uses V9 with the claim verifier.

| Split | Previous Top-1 | V10 Top-1 | V10 Top-5 | Corrected | Lost |
|---|---:|---:|---:|---:|---:|
| Validation | 94.57% (209/221) | 95.48% (211/221) | 99.55% (220/221) | 3 | 1 |
| Test | 89.33% (201/225) | 88.89% (200/225) | 98.22% (221/225) | 3 | 4 |

The test result fell three correct predictions short of exceeding 90%.
The correct ID ranked second on 15 of the 25 misses. Run
`python -m pill_recognition.scripts.review_pill_v10 --split test` after evaluation to rebuild
the [local side-by-side error review](evaluation/pill_v10_test_pairs_misses.html).
The report links to local images under `pill_recognition/data/raw/`.

Consumer IDs and image file hashes were disjoint across the three paired
splits. There are 145 distinct test IDs across the 225 pairs. Earlier models
used this same benchmark, so an independent dataset is needed for a fresh
estimate. These percentages measure exact catalog ID retrieval only.
The images have no verified authenticity labels.

## V11 lookalike comparison

V11 reached **90.67% Top-1 on the existing ePillID test split** with no new
human-reviewed text. The eight proposed labels in the
[local review form](data/annotations/v11_review.html) were pending and
excluded. The frozen V9 reader still incorporates earlier AI annotations.

| Split | V10 Top-1 | V11 Top-1 | V11 Top-5 | Corrected | Lost |
|---|---:|---:|---:|---:|---:|
| Validation | 211/221 | 95.93% (212/221) | 99.55% (220/221) | 1 | 0 |
| Test | 200/225 | 90.67% (204/225) | 98.67% (222/225) | 5 | 1 |

The correct ID ranked second in 15 of the 21 [test misses](evaluation/pill_v11_test_pairs_misses.html).
The [prediction file](evaluation/pill_v11_test_pairs_results.csv) records both
versions' ranks for every pair. The evaluation counts exact matches from all
4,902 reference IDs. Consumer photos and product IDs are disjoint between
paired splits. The fixed catalog is shared. These 225 test pairs represent
145 IDs and have been evaluated in prior versions. A fresh cohort would be
needed for independent confirmation. No counterfeit labels were evaluated.

### How V11 works

For each of the 659 training pairs, V11 adds the closest two visual matches
to the true reference that are absent from the four consumer-image negatives.
This yields 3,954 negative comparisons. Similarity is determined from image
embeddings. A separate loss term targets the strongest wrong match in
each training group. The model compares local CNN activations with explicit
character probabilities across both faces at multiple scales. It evaluates
each of six finalists against the others, allowing either front/back order.

The final score combines the earlier verifier and V10 with the new CNN and a
penalty for generic-looking references. The penalty uses average similarity
to the nearest 20 other gallery entries. No IDs are excluded from retrieval.
Validation selected epoch 4 of 12, blend 0.75, CNN weight 0.005 and penalty
0.8. The test split was excluded from V11 checkpoint and weight selection.

### Reproduce the baseline

Start from the same frozen V10 and upstream checkpoints. The first command
replaces the working V11 checkpoint. Skip it to evaluate existing weights.
The original local run is also preserved as
`pill_recognition/weights/pill_matcher_v11_baseline.pth`. Weights are ignored by Git.

```bash
python -m pill_recognition.training.train_pill_v11 --allow-unreviewed-baseline
python -m pill_recognition.scripts.evaluate_pill_v11 --split val
python -m pill_recognition.scripts.evaluate_pill_v11 --split test
python -m pill_recognition.scripts.review_pill_v10 --version v11 --split test
```

For one pair, add `--v11` to the [photo check command](docs/pill_claim_check.md).
The default verifier remains available without a flag.

### Add reviewed text

Open the [review form](data/annotations/v11_review.html) locally with the
dataset in place. Correct the text as needed and confirm only legible lines.
The form exports the selected rows with reviewer initials. Review applies
to the text only. The character positions are approximate. Use this command
to keep the reviewed experiment separate from the baseline.

```bash
python -m pill_recognition.training.train_pill_v11 --annotations ~/Downloads/v11_verified.csv --output pill_recognition/weights/pill_matcher_v11_reviewed.pth
python -m pill_recognition.scripts.evaluate_pill_v11 --split val --checkpoint pill_recognition/weights/pill_matcher_v11_reviewed.pth --output-dir pill_recognition/evaluation/v11_reviewed
```

The loader checks the training image allowlist, reviewer field, confirmation
status, alphabet and geometry. It relies on the reviewer’s attestation.
Confirmed rows fine-tune the last OCR block and classifier before feature
extraction. Each checkpoint stores the reader state, annotation file digest,
confirmed line count and upstream model digests.

## V12 print and color comparison

The [V11 error analysis](docs/v11_error_analysis.md) examines all 21 missed
test pairs. The review informed the design, so the reused test split is an
exploratory benchmark. V12 training and checkpoint selection use only training
and validation queries. Ground truth is never inserted into a search result.

The earlier search still covers all 4,902 reference IDs. V12 rescores all
15 shortlisted IDs. The first six start with V11 scores. The remaining nine
start 0.04 apart below the lowest V11 score, preserving their original order.
For both faces and both possible side assignments, it combines three signals.

- A shared CNN compares registered intensity and ink patterns under eight
  scale choices, quarter turns and small translations.
- A color branch compares the two halves separately using relative channel
  intensities to reduce sensitivity to brightness.
- A geometric check rewards RootSIFT matches that agree on scale, location
  and rotation. Isolated matches cannot earn a bonus.

The model trained on 659 pairs, each with six distinct wrong IDs. The loss
combines full-pair ranking, the hardest competitor and auxiliary supervision
on the individual faces and color scores. Validation selected epoch 9 of 10
with a CNN weight of 0.005, color multiplier of 2 and geometry weight of 0.4.

| Split | V11 Top-1 | V12 Top-1 | V12 Top-5 | Corrected | Lost |
|---|---:|---:|---:|---:|---:|
| Validation | 212/221 | 96.38% (213/221) | 99.55% (220/221) | 1 | 0 |
| Test | 204/225 | 91.56% (206/225) | 99.11% (223/225) | 5 | 3 |

V12 was eight correct predictions short of exceeding 95% on test.
The [side-by-side review](evaluation/v11_to_v12_review.html) shows all
original misses and new errors. Open it locally with the dataset in place.
The [test CSV](evaluation/pill_v12_test_pairs_results.csv) contains all
225 paired queries across 145 products. This measures exact catalog ID
retrieval. Authenticity was not evaluated.

Use the frozen V11 and upstream checkpoints. The first command replaces
`pill_recognition/weights/pill_matcher_v12.pth`. Skip it to evaluate existing local weights.

```bash
python -m pill_recognition.training.train_pill_v12
python -m pill_recognition.scripts.evaluate_pill_v12 --split val
python -m pill_recognition.scripts.evaluate_pill_v12 --split test
python -m pill_recognition.scripts.review_pill_v10 --version v12 --split test
```

To check a pair of photos, add `--v12` to the
[photo check command](docs/pill_claim_check.md). The default is unchanged.
