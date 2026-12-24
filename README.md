# Counterfeit Pill Detector App

An AI-powered medication screening application designed to identify
potential visual inconsistencies in pharmaceutical pills using images
of both their front and back sides.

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

### Upcoming

- [ ] Shared ResNet-18 CNN implementation
- [ ] Metric learning and feature extraction
- [ ] CNN training and evaluation
- [ ] Reference similarity comparison
- [ ] Visual anomaly detection
- [ ] Uncertainty estimation
- [ ] Additional verified sample acquisition
- [ ] Application interface development
- [ ] Multimodal integration

## Proposed Model Architecture

The application will use a shared CNN to process the front and back
images of a pill. Both images will pass through the same feature
extractor, and their visual representations will be combined for
reference comparison and anomaly screening.

```mermaid
flowchart TD
    A[Front Image] --> C[Shared ResNet-18]
    B[Back Image] --> C
    C --> D[Front Features]
    C --> E[Back Features]
    D --> F[Combined Pill Representation]
    E --> F
    F --> G[Reference Similarity Comparison]
    G --> H[Anomaly Detection]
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
| Scikit-learn | Machine learning and model evaluation |
| Matplotlib | Data visualization |
| Conda | Environment management |
| Git and GitHub | Version control and collaboration |
| VS Code | Development environment |

## Project Structure

```text
Counterfeit-Pill-Detector-App/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── __init__.py
│   └── pill_dataset.py
├── scripts/
│   ├── test_environment.py
│   ├── inspect_dataset.py
│   ├── preprocess_dataset.py
│   ├── create_splits.py
│   ├── create_pairs.py
│   ├── test_dataloader.py
│   ├── test_paired_dataloader.py
│   └── visualize_batch.py
├── models/
├── training/
├── evaluation/
├── weights/
├── requirements.txt
├── .gitignore
└── README.md
```

The models, training, evaluation, and weights directories are
reserved for upcoming development.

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
python -m scripts.preprocess_dataset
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
