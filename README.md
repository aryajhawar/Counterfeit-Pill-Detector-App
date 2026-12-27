# Counterfeit Pill Detector App

This project compares front and back pill photographs with a reference
gallery and extracts printed text from medication packaging. The two
workflows run independently.

## Overview

The Counterfeit Pill Detector App aims to provide an accessible,
low-cost medication screening solution using computer vision,
deep learning, metric learning, and anomaly detection.

The application will analyze both sides of a pill, extract visual
features, and compare them against known medication reference images
to identify potentially suspicious deviations.

The system is intended to support preliminary screening rather than
provide definitive authentication or determine whether a medication
is safe to consume.

## Planned Features

- Front and back pill image analysis
- Shared dual-input ResNet-18 architecture
- Pill identification using reference image matching
- Visual feature extraction and similarity scoring
- Anomaly detection
- Uncertainty estimation and inconclusive results
- User-friendly image upload and screening interface
- Packaging image analysis and OCR
- Spectral analysis integration

## Current Development Status

### Completed

- [x] GitHub repository and development environment setup
- [x] ePillID dataset acquisition
- [x] Dataset inspection and metadata validation
- [x] Image path resolution
- [x] Training, validation, and testing splits
- [x] Overlap and image coverage checks
- [x] Front and back image pairing
- [x] Individual-image PyTorch Dataset
- [x] Paired-image PyTorch Dataset
- [x] DataLoader implementation and testing
- [x] Image visualization and visual validation
- [x] Shared ResNet-18 encoder and metric learning
- [x] Paired gallery evaluation and V6 imprint reranking
- [x] V7 trainable imprint comparison, multi-scale features and hard negatives
- [x] V8 character detection and gallery-wide imprint search
- [x] V9 real-image imprint fine-tuning and comparison of the top two candidates
- [x] Packaging manifest, image preprocessing and English OCR

### Upcoming

- [ ] Visual anomaly detection
- [ ] Uncertainty estimation
- [ ] Additional verified sample acquisition
- [ ] Application interface development
- [ ] Packaging metadata extraction, reference matching and integration

## Model Architecture

The shared ResNet-18 produces a normalized 512-dimensional embedding
for each side. V5 averages the two cosine similarities for each possible
front/back assignment and keeps the better assignment. V6 adds a second
matching stage. Anomaly screening remains planned work.

```mermaid
flowchart TD
    A[Front Image] --> C[Shared ResNet-18]
    B[Back Image] --> C
    C --> D[Front Features]
    C --> E[Back Features]
    D --> F[Combined Pill Representation]
    E --> F
    F --> G[Full gallery search]
    G --> K[Top 12 imprint, shape and color comparison]
    K -.-> H[Planned anomaly detection]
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

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Primary programming language |
| PyTorch | Deep learning framework |
| Torchvision | Pretrained CNNs and image transformations |
| NumPy | Numerical computations |
| Pandas | Dataset preparation and metadata management |
| Pillow | Image loading |
| OpenCV | Image preprocessing |
| EasyOCR | English text detection and recognition on packaging |
| Scikit-learn | Machine learning and model evaluation |
| Matplotlib | Data visualization |
| Conda | Environment management |
| Git and GitHub | Version control and collaboration |
| VS Code | Development environment |

## Project structure

| Folder | Contents |
|---|---|
| [pill_recognition/](pill_recognition/) | ResNet, imprint networks and comparison models in `models/`, trainers in `training/`, preparation and evaluation in `scripts/` |
| [package_analysis/](package_analysis/) | Packaging dataset tools, image preprocessing, EasyOCR and command handlers |
| `data/` | Pill dataset loader, annotations, local pill data and `packaging/` inputs and outputs |
| `weights/` | Local pill checkpoints and feature caches |
| `evaluation/` | Exact-ID evaluation results |
| `tests/` | Regression and integration tests for both workflows |

Run commands from the repository root. The root `models/`, `training/`
and `scripts/` packages preserve existing imports and module commands.
For example, `python -m training.train_pill_v5 --help` and
`python -m pill_recognition.training.train_pill_v5 --help` use the same file.
The first evaluation after a source change may rebuild local feature caches.

## Packaging analysis

Install the project requirements in a fresh environment. EasyOCR uses
`opencv-python-headless`, which provides `cv2`. Install only one OpenCV
distribution per environment. The first OCR call downloads English model
weights to `~/.EasyOCR/model/` by default. Subsequent inference runs locally
on CPU. Preprocessing and dataset tools work without loading the OCR model.

Place JPEGs directly under
`data/packaging/raw/images/mobile_captured_drug_packs/` and a single demo
photo at `data/packaging/raw/images/test_image.jpg`. Override these paths
with `--image-dir` for dataset commands or `--image` for individual images.

```bash
python -m scripts.build_packaging_manifest
python -m scripts.inspect_packaging_dataset
python -m scripts.test_preprocessing
python -m scripts.test_ocr
python -m scripts.compare_ocr
```

Outputs go to `data/packaging/processed/`. The manifest records unreadable
files alongside readable ones. A missing, empty or entirely unreadable
dataset leaves the previous manifest intact. Sampling skips unreadable
JPEGs and reports their filenames. The comparison prints OCR confidence
for both versions of an image. Assess accuracy against transcribed labels.
Metadata extraction, reference matching and pipeline orchestration are
placeholders. No custom packaging classifier has been trained.

## Tests

```bash
python -m unittest discover -s tests -v
RUN_EASYOCR=1 python -m unittest discover -s tests -v
```

The second command includes real OCR inference on a generated label. Neither
command requires local pill photographs or a packaging dataset.

## Compare V5 and V6

Run from the repository root with the prepared ePillID data and
`weights/pill_cnn_metric_v5.pth`. The encoder checkpoint is local and
excluded from Git. Both models use the same weights. This command reads
the checkpoint without retraining or replacing it.

```bash
conda activate pill-detector
python -m scripts.evaluate_pill_v6 \
    --gallery-csv data/processed/reference_gallery.csv \
    --val-pairs-csv data/processed/val_pairs.csv
```

The paths above are the defaults. Append
`--test-pairs-csv data/processed/test_pairs.csv` to evaluate a fixed model
on the test pairs in the same run. Each run writes predictions, exact
target ranks, and the V6 shortlist's first five IDs to
`evaluation/pill_v6_<pairs file stem>_results.csv`.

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
python -m scripts.evaluate_pill_v7
python -m scripts.evaluate_pill_v7 --pairs-csv data/processed/test_pairs.csv
```

The evaluator requires both `weights/pill_cnn_metric_v5.pth` and
`weights/pill_matcher_v7.pth`. It checks that the encoder matches the one
used for training. Predictions are in `evaluation/pill_v7_<pairs file stem>_results.csv`.
The first run caches features under `weights/v7_cache/`. The cache can be
regenerated from the prepared data and encoder. Checkpoints and cache
files are excluded from Git.

To train a fresh model while keeping the measured checkpoint intact, run

```bash
python -m training.train_pill_v7 --output weights/v7_retrain.pth
python -m scripts.evaluate_pill_v7 --checkpoint weights/v7_retrain.pth --output-dir evaluation/retrain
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
`--augmentation light --epochs 18 --unpaired-csv data/processed/train_unpaired.csv`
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
python -m scripts.evaluate_pill_v8
python -m scripts.evaluate_pill_v8 --pairs-csv data/processed/test_pairs.csv
```

The evaluator needs the V5 encoder, the selected V7 checkpoint and
`weights/imprint_ocr_v8_final.pth`. The first run builds caches under
`weights/v7_cache/`. The results in `evaluation/pill_v8_<pairs file stem>_results.csv`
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
python -m training.train_imprint_v8
python -m training.train_imprint_v8 --init weights/imprint_ocr_v8.pth --steps 1600 --output weights/imprint_ocr_v8_final.pth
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

`data/annotations/train_imprints_v9.csv` contains 401 partial transcriptions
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
python -m training.train_imprint_v9
python -m training.train_pill_v9
python -m scripts.evaluate_pill_v9
python -m scripts.evaluate_pill_v9 --pairs-csv data/processed/test_pairs.csv
```

The comparator learned from 2,636 comparisons between each training pair's
true ID and four visually similar incorrect IDs. Validation selected epoch
7 and weight 0.03. A negative value of `margin_for_v8_winner` in the output
CSV means the comparator reversed the top two. The margin is uncalibrated.
The local files `weights/imprint_ocr_v9.pth` and `weights/pill_comparator_v9.pth`
are excluded from version control.

| Split | V8 Top-1 | V9 Top-1 | V9 Top-5 | Corrected | Lost |
|---|---:|---:|---:|---:|---:|
| Validation | 209/221 | 94.57% (209/221) | 99.10% (219/221) | 6 | 6 |
| Test | 194/225 | 88.89% (200/225) | 98.67% (222/225) | 11 | 5 |

These are exact catalog ID matches on the same splits used for previous
versions. The correct test ID ranked second 15 times and outside the top
two 10 times. Exceeding 90% requires at least 203 correct matches out of 225.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/aryajhawar/Counterfeit-Pill-Detector-App.git

cd Counterfeit-Pill-Detector-App
```

### 2. Create a Conda Environment

```bash
conda create -n pill-detector python=3.11
conda activate pill-detector
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Verify the Environment

```bash
python -m scripts.test_environment
```

The project supports CPU execution and Apple Silicon GPU
acceleration through PyTorch MPS when available.

## Dataset Setup

Download the ePillID dataset from its official release page:

https://github.com/usuyama/ePillID-benchmark/releases

Extract the dataset into the following directory:

```text
data/raw/ePillID_data/
```

The raw datasets and generated processed datasets are excluded
from Git version control.

## Data Preparation Pipeline

Run the following commands from the project root.

### 1. Inspect the Dataset

```bash
python -m scripts.inspect_dataset
```

Examines available images, metadata, dataset dimensions, and
missing values.

### 2. Preprocess the Dataset

```bash
python -m scripts.preprocess_data
```

Validates image paths, creates an image manifest, organizes
reference pairs, and examines the original dataset folds.

### 3. Generate Dataset Splits

```bash
python -m scripts.create_splits
```

Creates training, validation, and testing datasets while
checking for overlapping pill types and duplicate image paths
across folds.

### 4. Construct Front and Back Pairs

```bash
python -m scripts.create_pairs
```

Pairs front and back images with matching pill type identifiers
and preserves unpaired photographs for supplementary training.

### 5. Test PyTorch Data Loading

```bash
python -m scripts.test_dataloader
python -m scripts.test_paired_dataloader
```

Verifies image transformations, tensor dimensions, labels,
and batch loading.

### 6. Visualize the Prepared Dataset

```bash
python -m scripts.visualize_batch
```

Displays standalone pill photographs alongside paired front
and back images for visual validation.

## Development Workflow

The project follows a modular machine learning development
pipeline:

```text
Raw Dataset
    ↓
Dataset Inspection
    ↓
Data Preprocessing
    ↓
Training / Validation / Testing Splits
    ↓
Front and Back Image Pairing
    ↓
PyTorch Dataset and DataLoader
    ↓
CNN Feature Extraction
    ↓
Reference Similarity Matching
    ↓
Anomaly Detection
    ↓
Screening Application
```

## References

- [ePillID Benchmark Repository](https://github.com/usuyama/ePillID-benchmark)
- [ePillID Research Paper](https://arxiv.org/abs/2005.14288)
- [PyTorch Documentation](https://pytorch.org/docs/stable/)
- [Torchvision Documentation](https://pytorch.org/vision/stable/)
- [openFDA Drug NDC Directory](https://open.fda.gov/apis/drug/ndc/)
- [FDA Counterfeit Medicine Information](https://www.fda.gov/drugs/buying-using-medicine-safely/counterfeit-medicine)

## Disclaimer

This project is currently under development and is not a
clinically validated medical device.

Visual appearance alone cannot establish medication
authenticity, chemical composition, dosage, or safety.

The application must not be used as the sole basis for deciding
whether a medication is safe to consume. Suspicious or unknown
medications should be assessed by qualified professionals using
appropriate verification and testing methods.
