# Counterfeit Pill Detector App

The project has two image workflows and an experimental spectrometer workflow. Run all commands from the repository root.

| Workflow | Input | Start here |
|---|---|---|
| **1 · [Pill recognition](pill_recognition/)** | Front and back photos of a pill | [Prepare ePillID](pill_recognition/README.md#dataset-setup) · [Screen two photos](pill_recognition/docs/pill_authenticity.md) · [V12 results](pill_recognition/evaluation/pill_v12_test_pairs_results.csv) |
| **2 · [Packaging analysis](package_analysis/)** | Box, label and blister pack images | [Brand matching](package_analysis/docs/brand_matching.md) · [Dataset inventory](package_analysis/docs/datasets.md) · [OCR and model training](package_analysis/README.md) |
| **3 · [Spectral analysis](spectral_analysis/)** | Laboratory NIR spectra or AS7265x field-kit CSV | [Held-out results](spectral_analysis/evaluation/held_out.json) · [Sensor instructions](spectral_analysis/README.md#as7265x-field-kit) |

V12 identifies pill products. The [counterfeit research pilot](pill_recognition/docs/published_pills.md) is separate. A visual match cannot establish authenticity, contents or safety.

## Spectrometer pilot

The [1D CNN study](spectral_analysis/README.md) tested 20 configurations. The selected CNN detected 455 of 600 lactose dilutions on a held-out brand and flagged none of 201 unmodified scans. All 145 misses involved 10% added lactose. These laboratory results do not establish counterfeit detection or performance on the AS7265x sensor.

## Blister ensemble

The [calibrated ensemble](package_analysis/docs/foil_ensemble.md) scored 90.79% and 90.22% balanced accuracy on simulated changes. Among 200 unmodified photos it reduced inconclusive decisions from 81 to 68, while reviews fell from 53 to 52. It missed more changes on the second test and remains experimental.

## Blister print recovery

The [deformation and OCR study](package_analysis/docs/foil_recovery.md) achieved 90.79% and 91.88% balanced accuracy on two simulated print tests. Across 200 photos, secondary references and revised scoring reduced inconclusive outcomes from 132 to 81 while reviews rose from 19 to 53. This command remains experimental.

## Blister print inspection

The [blister-specific study](package_analysis/docs/foil.md) improved balanced accuracy on simulated print changes from 82.24% to 89.47%. It reduced reviews of 40 unmodified photos from 24 to nine, with 21 inconclusive. Five additional products scored 88.75% on eligible region pairs. The experimental command requires a specific reference and leaves authenticity undetermined.

## CNN 2 print inspection

The [experimental print inspector](package_analysis/docs/print_audit.md) checks numeric strength, typography, manufacturer logos and stable printed information against a specific enrolled package. It flagged all 44 wrong-strength claims across three families, mostly through alternate template matching. Among 74 matching claims it flagged five and left 15 inconclusive. It also flagged 24 of 40 unmodified blister photos, so it remains separate from the default verifier.

## CNN 2 generalization

The [packaging generalization study](package_analysis/docs/generalization.md) improved top-1 blister identification from 217 to 248 of the original 265 queries. On aligned blister images the border-only diagnostic fell from 58.11% to 50.75%. Mobile claim accuracy fell to 92.42%, so the new model has a separate experimental command. With 1,520 additional reference photos the same model identified 262/265. This larger gallery changes the benchmark.

## Two-view identification and packaging verification

After 20 trials per model, the [RxImage comparison](pill_recognition/docs/rx_rank.md) tied V12 on 206/225 held-out pill pairs. V12 remains the default. The [packaging verifier](package_analysis/docs/verification.md) identified 66/66 mobile queries and 217/265 independently sourced blister queries. The mobile border-only control reached 71.21% balanced accuracy. Both tasks measure product matching. Neither validates counterfeit detection.

## Adaptive ensemble experiment

The [adaptive ensemble](pill_recognition/docs/adaptive.md) learns separate weights for pair, imprint and surface evidence on each photo pair. It caught 154 of 225 lookalike swaps and flagged 21 matched pairs. The imprint screen remains the primary research decision.

## Experimental surface comparison

The [surface and simulated mark study](pill_recognition/docs/surface.md) flagged 11 of 16 published counterfeit examples and 4 of 11 comparison controls. Lookalike detection fell to 157 of 225. The imprint screen remains the primary visual check.

## Imprint checks after identification

The [imprint screen](pill_recognition/docs/imprint_anomaly.md) independently compares each face with other products. It flagged 162 of 225 lookalike swaps and 7 of 16 published counterfeit examples. Five published counterfeits looked consistent. Authenticity remains undetermined.

## Anomaly detection after identification

The [front and back anomaly screen](pill_recognition/docs/pair_anomaly.md) compares the photos with each other and with V12's best reference. It reports visual inconsistencies, ambiguous IDs and close matches. The [evaluation](pill_recognition/evaluation/screening/anomaly/test.json) shows 85.11% balanced accuracy on constructed mismatches and matched pairs. Only 5 of 16 published counterfeit examples were flagged. Authenticity remains undetermined.

## Dual-view ResNet-18 pilot

The [two-photo research classifier](pill_recognition/docs/dual_view.md) reused the trained V5 encoder and fit a new head on 18 published pairs. It agreed with 2 of 6 agency labels. Verified phone-photo accuracy remains unknown.

## Where files belong

Each workflow owns its models, scripts, training code, tests, data, saved weights and evaluation results. Place new, unsorted datasets in the matching local folder.

| Pill photos | Packaging photos |
|---|---|
| `pill_recognition/data/raw/incoming/` | `package_analysis/data/raw/incoming/` |

Incoming files stay outside the training lists until reviewed. Git excludes raw data, processed datasets, weights and caches. See the [pill data guide](pill_recognition/data/README.md) and [packaging data guide](package_analysis/data/README.md) for the expected filenames. Image inference needs local data and checkpoints. The spectral workflow includes two small public research checkpoints. Place field-kit CSVs in `spectral_analysis/data/raw/kit/`.

Shared fitting utilities live in [screening/](screening/). Root-level `data`, `models`, `scripts` and `training` preserve earlier Python imports and module commands. For example, `python -m training.train_pill_v5 --help` uses the same trainer as `python -m pill_recognition.training.train_pill_v5 --help`. Use the model-specific paths in new commands.

### Existing local datasets

If your checkout still uses the earlier layout, move your local files according to this table. Skip any path already linked to its destination. Keep both copies if files differ.

| Former location | Current location |
|---|---|
| `data/packaging/` | `package_analysis/data/` |
| `data/raw/roboflow/` and `data/processed/roboflow/` | Corresponding folders under `package_analysis/data/` |
| Other pill files in `data/raw/` and `data/processed/` | Corresponding folders under `pill_recognition/data/` |
| Pill checkpoints and cache in `weights/` | `pill_recognition/weights/` |
| Local pill reports in `evaluation/` | `pill_recognition/evaluation/` |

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

## Tests

```bash
python -m unittest discover -s tests -v
RUN_EASYOCR=1 python -m unittest discover -s tests -v
```

The second command includes real OCR inference on a generated label. Neither
command requires local pill photographs or a packaging dataset.

Run one suite with `python -m unittest discover -s pill_recognition/tests`, `python -m unittest discover -s package_analysis/tests` or `python -m unittest discover -s spectral_analysis/tests`.

## Project goals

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
- [x] V10 dual-reader imprint CNN and six-candidate comparison
- [x] V11 lookalike training and optional imprint review workflow
- [x] V12 print and color comparison with geometric verification
- [x] V12 two-photo visual screening with review and inconclusive results
- [x] Packaging manifest, image preprocessing and English OCR

### Upcoming

- [ ] Train and evaluate authenticity predictions on independently verified samples
- [ ] Additional verified sample acquisition
- [ ] Application interface development
- [ ] Packaging metadata extraction, reference matching and integration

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
