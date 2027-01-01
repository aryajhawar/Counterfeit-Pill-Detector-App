# Veralytix · Medication screening research

Veralytix compares pill photos, packaging and light measurements with known examples. Three independent workflows can now feed a [single research decision](screening/README.md) for one registered tablet and product claim.

| Workflow | What you provide | What you learn |
|---|---|---|
| [CNN 1 · Pill recognition](#cnn-1-pill-recognition) | Front and back photos of one pill | Which catalog entry looks closest, and do both faces support that match? |
| [CNN 2 · Packaging analysis](#cnn-2-packaging-analysis) | A package photo and a claimed product | Does the photo match a known package, and which printed details need review? |
| [CNN 3 · Spectral analysis](#cnn-3-spectral-analysis) | Laboratory spectra or AS7265x sensor readings | Can we distinguish controlled formulations or check a product's optical signature? |

**Research use only.** Veralytix has not been clinically validated. A close match cannot establish authenticity, ingredients, dose or safety. The project has no validated overall counterfeit detection rate. Do not use these results to decide whether to take a medication.

[Run a saved experiment](#quick-start) · [Find the code and data](#repository-guide) · [Run tests](#tests) · [What's next](#next-steps)

The [packaging-guided experiment](screening/guidance/README.md) uses a printed product code or barcode and CNN 2 artwork to choose a CNN 1 pill reference. On a simulated wrong-package test, the optional accurate reader flagged 21 of 32 cases and left 11 inconclusive. Physical package and tablet pairs are still needed to measure counterfeit detection.

## Multimodal fusion

The [decision engine](screening/fusion.py) combines the V12 imprint screen, V2 package verifier and 18-band sensor workflow. A reliable conflict triggers **review**. Missing or ambiguous evidence without an alert leaves the result **inconclusive**. Only three supporting inputs can give **consistent**. The illustrative weighted index cannot cancel an alert.

Run `python -m screening.replay` from the repository root to replay [1,337 single-input claims](screening/evaluation/unpaired.json) and inspect [simulated conflicts](screening/evaluation/simulated.json). No physical specimen in the current datasets links all three measurements, so combined accuracy is unknown. See the [field-kit instructions](screening/README.md#run-one-linked-case) and [seven-way comparison](screening/README.md#measure-the-contribution-of-each-input).

## How to read the results

**Identification** ranks known products. **Verification** asks whether the evidence for a claimed product is strong enough to accept it. **Anomaly detection** looks for specific discrepancies. A product can rank first and still fail verification.

For example, in the [expanded blister results](package_analysis/evaluation/generalization/expanded_predictions.csv), one Amalong photo ranked Amalong first. Its similarity score of 0.662 fell below the 0.836 verification threshold, so the system flagged the claim. That score measures resemblance. It is not a probability of authenticity.

The studies below use different datasets and tasks. Some test sets were reused during development. Their scores cannot be averaged into an accuracy for the whole product.

## CNN 1. Pill recognition

1. [Prepare the photos](pill_recognition/training/pill_photos.py). The program checks for duplicates and insufficient detail, corrects orientation and pads each photo to 224 × 224 pixels.
2. [Encode both faces](pill_recognition/models/pill_cnn.py). The same ResNet-18 convolutional neural network (CNN) processes each side. Its original two-view model joins two lists of 512 numbers that describe visual patterns. Later versions also use details from intermediate layers.
3. [Rank the candidates](pill_recognition/models/pill_matcher_v12.py). The search covers 4,902 catalog IDs. V12 compares the 15 finalists using aligned markings, color and the positions of distinctive points. It tries both possible front and back assignments.
4. [Check the imprints](pill_recognition/scripts/screen_imprint.py). Each face gets a separate comparison against alternative references. Conflicting evidence can trigger a review. An ambiguous identification can yield an inconclusive result. Even when the research label is `real_looking`, authenticity stays `undetermined`.

| Question | Recorded result |
|---|---|
| Did V12 rank the correct product first? | [206/225 pairs (91.56%)](pill_recognition/evaluation/pill_v12_test_pairs_results.csv) across 145 products |
| Was the correct product in the first five? | 223/225 pairs (99.11%) |
| Did the imprint screen flag deliberately swapped lookalike faces? | [162/225 swaps (72.00%)](pill_recognition/docs/imprint_anomaly.md), with 21 false alerts on 225 matched pairs |
| Did it flag published counterfeit examples? | 7/16 flagged, 5 appeared consistent and 4 were inconclusive |

V12 and the imprint screen remain the primary research workflow. Adding [RxImage references](pill_recognition/docs/rx_rank.md) tied V12. The [surface model](pill_recognition/docs/surface.md) flagged 11/16 published counterfeits but also flagged 4/11 comparison controls. The [adaptive ensemble](pill_recognition/docs/adaptive.md) missed more lookalike swaps than the imprint screen.

The [product-specific detector](pill_recognition/docs/product_profile.md) caught 178/225 lookalike swaps with 10/225 matched false flags when given the expected product ID. Automatic mode caught 152 swaps with 17 false flags. On a separate supplied-reference check it missed all 17 single-sided published counterfeits. It remains experimental.

The [single- and two-photo counterfeit pilot](pill_recognition/docs/mixed_view.md) ran 20 trials. On a held-out Brazilian study it flagged 11 of 12 counterfeits and both genuine controls (45.83% balanced accuracy). It matched 2 of 6 US agency labels. The pilot remains separate from screening and fusion.

For the model history, see the [V5–V12 training guide](pill_recognition/README.md), [direct two-photo classification pilot](pill_recognition/docs/dual_view.md), [pair consistency study](pill_recognition/docs/pair_anomaly.md) and [published sample sources](pill_recognition/docs/published_pills.md).

## CNN 2. Packaging analysis

The [original verifier](package_analysis/pipeline.py) locates the package and compares it with saved reference photos. It combines a separate ResNet-18 model, local artwork matches and optical character recognition (OCR) for printed text. The [V2 experiment](package_analysis/scripts/verify_interior.py) trims image borders, aligns the package and combines features from ResNet-18 and a second vision model, DINOv2, with geometric matches.

The same 265 blister photos across 53 products were used for all three comparisons. Each photo also contributed a correct claim and a competing claim for the binary verification test.

| Blister experiment | Reference photos | Correct first choice | Binary claim accuracy |
|---|---:|---:|---:|
| [Original verifier](package_analysis/docs/verification.md) | 265 | 217/265 (81.89%) | 81.89% |
| [V2](package_analysis/docs/generalization.md) | 265 | 248/265 (93.58%) | 86.42% |
| [V2 with expanded gallery](package_analysis/docs/generalization.md#additional-reference-coverage) | 1,785 | 262/265 (98.87%) | 94.15% |

The expanded gallery gave the same model more examples of each product. With inconclusive outcomes counted as unresolved, it made 494/530 correct claim decisions (93.21%). Different photographs may show the same physical pack.

**Background check.** On the original blister set, a [diagnostic using only the outer ten pixels](package_analysis/docs/generalization.md#border-only-diagnostics) scored 58.11% on standardized photos and 50.75% after alignment. Chance was 50%. Other background cues may remain. V2 stays experimental because claim accuracy on the separate mobile set fell from 100% to 92.42%.

**Print inspection.** Separate tools compare [strength, typography, logos and printed information](package_analysis/docs/print_audit.md) against an exact package variant. The [blister inspector](package_analysis/docs/foil.md) and [alignment and OCR experiments](package_analysis/docs/foil_recovery.md) address wrinkled foil and hard-to-read digits. The [calibrated ensemble](package_analysis/docs/foil_ensemble.md) reached 90.79% and 90.22% balanced accuracy on two tests of simulated edits. Balanced accuracy averages the detection rate on edits and the share of unchanged regions correctly left unflagged. Across 200 unmodified photos, 52 triggered review and 68 were inconclusive. No verified counterfeit packs were used in these tests.

## CNN 3. Spectral analysis

A spectrometer measures light at a series of wavelengths. A [one-dimensional CNN](spectral_analysis/models.py) looks for patterns across neighboring wavelengths, much as an image CNN looks for patterns across neighboring pixels.

### Laboratory experiments

The [benchmark](spectral_analysis/benchmark.py) compared 20 CNN configurations with a support vector machine, random forest and multilayer neural network. It selected the CNNs on validation data before evaluating them on separate test scans.

- **Brand transfer.** The CNN trained and validated on Tylenol formulations and scored [81.90% accuracy and 87.92% balanced accuracy](spectral_analysis/evaluation/held_out.json) on TopCare. It flagged 455/600 diluted scans and 0/201 unmodified scans. The random forest reached 85.77% accuracy with six false alerts.
- **Mild dilution.** All 145 CNN misses came from the 200 scans with 10% added lactose. The 801 test scans cover eight formulation groups. Repeated scans may share a preparation.
- **Unknown mixtures.** A separate CNN classified [8/10 named samples](spectral_analysis/evaluation/mixture_groups.csv) correctly. Both misses involved isoniazid, which was absent from training.

![TopCare test showing the CNN missed most samples with 10% added lactose](spectral_analysis/evaluation/brand.png)

### AS7265x field kit

The lab models expect 228 measurements from 900.81 to 1700.98 nm. The planned sensor provides 18 bands from 410 to 940 nm. Only the 940 nm band center falls inside the lab range. **The lab checkpoints cannot process AS7265x readings directly.**

The [sensor workflow](spectral_analysis/sensor.py) uses dark and white references to correct for illumination. It checks five repositioned scans per tablet, computes their mean and spread, and keeps related lots and packages in the same data split. It can train a separate product classifier and flag inconsistent claims once measured data are available. Sensor accuracy remains unknown.

[Collection instructions](spectral_analysis/README.md#as7265x-field-kit) · [CSV templates](spectral_analysis/templates/) · [Laboratory data and assay study](spectral_analysis/README.md#local-tablet-data)

## Quick start

The easiest experiment to reproduce from a fresh clone is the laboratory spectral benchmark. The two trained CNNs are included. No physical sensor or local image collection is required.

### Installation

Use Python 3.11. If you already have this branch checked out, start in the repository root and skip cloning.

```bash
git clone --branch main https://github.com/aryajhawar/Counterfeit-Pill-Detector-App.git
cd Counterfeit-Pill-Detector-App
conda create -n pill-detector python=3.11
conda activate pill-detector
python -m pip install -r requirements.txt
python -m pill_recognition.scripts.test_environment
```

### Replay the laboratory results

```bash
python -m spectral_analysis.sources
python -m spectral_analysis.replay
```

The first command downloads missing [public datasets](spectral_analysis/sources.json) and verifies their checksums. The second loads the saved models and checks their predictions against the recorded metrics and group counts. It leaves the trained models unchanged. See the [reproduction guide](spectral_analysis/README.md#reproduce-the-experiments) for retraining.

### Run the image workflows

These examples require local data and checkpoints. Replace the filenames and claimed product with your inputs.

**Pill photos.** Follow the [ePillID setup](pill_recognition/README.md#dataset-setup) and [imprint screening instructions](pill_recognition/docs/imprint_anomaly.md#run-on-a-pair). Use focused, tightly cropped photos of opposite sides of one pill.

```bash
python -m pill_recognition.scripts.screen_imprint --front front.jpg --back back.jpg
```

**Packaging.** Prepare the [original gallery and OCR cache](package_analysis/docs/verification.md#rebuild) first. That workflow uses macOS Vision and Swift. The second command also requires [V2 features and weights](package_analysis/docs/generalization.md#reproduction). Use the product name exactly as recorded in the gallery.

```bash
python -m package_analysis.pipeline --gallery pharmassist --image blister.jpg --claim Acemiz
python -m package_analysis.scripts.verify_interior --gallery pharmassist --image blister.jpg --claim Acemiz
```

## Repository guide

| Location | What lives there |
|---|---|
| [pill_recognition/](pill_recognition/) | Pill identification, imprint checks, surface analysis and model history |
| [package_analysis/](package_analysis/) | Package localization, artwork matching, OCR and print inspection |
| [spectral_analysis/](spectral_analysis/) | Spectral models, laboratory benchmarks and sensor calibration |
| [screening/](screening/) | Multimodal decision rules, field-kit inputs and comparison of individual and combined models |
| [screening/fit.py](screening/fit.py) | Shared training and threshold selection utilities for image experiments |
| [tests/](tests/) | Repository layout checks and test discovery across the three workflows |
| [requirements.txt](requirements.txt) | Python dependencies including PyTorch, Torchvision, OpenCV, SciPy and scikit-learn |

In the image workflows, `models/` defines the networks and comparison logic, `training/` fits them, and `scripts/` runs specific tasks. The learned parameters live in `weights/` or selected checkpoints under `evaluation/`. Evaluation folders also contain predictions, metrics and experiment logs. The spectral workflow keeps its Python modules directly under `spectral_analysis/`.

### Local data

Git excludes raw data, processed datasets, large image checkpoints and caches. Keep unreviewed images under `pill_recognition/data/raw/incoming/` or `package_analysis/data/raw/incoming/` until they are indexed. Place field-kit CSVs under `spectral_analysis/data/raw/kit/`. See the [pill data guide](pill_recognition/data/README.md) and [packaging data guide](package_analysis/data/README.md) for dataset-specific paths.

<details>
<summary>Moving data from an older checkout</summary>

The root-level `data`, `models`, `scripts` and `training` directories preserve older imports and commands. Use workflow-specific paths for new work. Skip any path already linked to its destination. Keep both copies if files differ.

| Former location | Current location |
|---|---|
| `data/packaging/` | `package_analysis/data/` |
| `data/raw/roboflow/` and `data/processed/roboflow/` | Corresponding folders under `package_analysis/data/` |
| Other pill files in `data/raw/` and `data/processed/` | Corresponding folders under `pill_recognition/data/` |
| Pill checkpoints and cache in `weights/` | `pill_recognition/weights/` |
| Local pill reports in `evaluation/` | `pill_recognition/evaluation/` |

</details>

## Tests

Run from the repository root. The second command opts into real OCR inference on a generated label and may download EasyOCR weights. Neither command needs local photographs.

```bash
python -m unittest discover -s tests -v
RUN_EASYOCR=1 python -m unittest discover -s tests -v
```

To run one workflow, replace `tests` with `pill_recognition/tests`, `package_analysis/tests`, `spectral_analysis/tests` or `screening/tests`. Passing software tests verifies code behavior. Model performance is measured separately in each workflow's evaluation reports.

## Next steps

- Collect linked pill photos, package photos and AS7265x readings from the same physical specimens, with verified reference labels and separate test lots.
- Measure how much the 18-band sensor adds beyond ordinary color photography. Investigate knowledge distillation if paired laboratory scans become available.
- Evaluate the fusion policy on linked test specimens and compare it with a learned model trained on out-of-fold scores when enough data are available.
- Evaluate independently verified counterfeit samples and develop a user-facing interface.

## References

- [ePillID benchmark](https://github.com/usuyama/ePillID-benchmark) and [research paper](https://arxiv.org/abs/2005.14288)
- [Packaging datasets and licenses](package_analysis/docs/verification.md#sources-and-partitions) and [Roboflow inventory](package_analysis/docs/datasets.md)
- [Spectral study and source license](spectral_analysis/README.md#cross-brand-evaluation)
- [PyTorch documentation](https://pytorch.org/docs/stable/) and [Torchvision documentation](https://pytorch.org/vision/stable/)
- [openFDA Drug NDC Directory](https://open.fda.gov/apis/drug/ndc/) and [FDA counterfeit medicine information](https://www.fda.gov/drugs/buying-using-medicine-safely/counterfeit-medicine)
