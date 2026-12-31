# CNN 2 · Packaging analysis

Use this workflow for medication packaging, blister packs and printed labels. Run commands from the [repository root](../README.md). For individual tablets, see [CNN 1](../pill_recognition/).

| Folder | Contents |
|---|---|
| [data](data/) | Local packaging datasets and indexes |
| [models](models/) | Packaging ResNet classifier |
| [training](training/) | Archive validation, duplicate grouping and training |
| [scripts](scripts/) | Manifest, COCO indexing, preprocessing and OCR commands |
| [weights](weights/) | Local classifier weights |
| [evaluation](evaluation/) | Packaging reports and split summaries |
| [tests](tests/) | Image processing, OCR and COCO tests |

## Blister ensemble

The [calibrated ensemble](docs/foil_ensemble.md) scored 90.79% and 90.22% balanced accuracy on simulated changes. Among 200 unmodified photos it reduced inconclusive decisions from 81 to 68, while reviews fell from 53 to 52. It missed more changes on the second test and remains experimental.

## Blister print recovery

The [deformation and OCR study](docs/foil_recovery.md) achieved 90.79% and 91.88% balanced accuracy on two simulated print tests. Across 200 photos, secondary references and revised scoring reduced inconclusive outcomes from 132 to 81 while reviews rose from 19 to 53. This command remains experimental.

## Blister print inspection

The [blister-specific study](docs/foil.md) improved balanced accuracy on simulated print changes from 82.24% to 89.47%. It reduced reviews of 40 unmodified photos from 24 to nine, with 21 inconclusive. Five additional products scored 88.75% on eligible region pairs. The experimental command requires a specific reference and leaves authenticity undetermined.

## Fine-grained print inspection

The [experimental print inspector](docs/print_audit.md) checks numeric strength, typography, manufacturer logos and stable printed information against a specific enrolled package. It flagged all 44 wrong-strength claims across three families, mostly through alternate template matching. Among 74 matching claims it flagged five and left 15 inconclusive. It also flagged 24 of 40 unmodified blister photos, so it remains separate from the default verifier.

## Generalization study

The [V2 retrieval experiment](docs/generalization.md) achieved 248/265 (93.58%) with the same 53 products and five references per product. The border-only probe on aligned blister images scored 50.75%. The earlier verifier remains available because mobile claim accuracy regressed. The separate expanded enrollment experiment reached 262/265 (98.87%) with the same queries and 1,785 reference photographs. See the study guide for the experimental CLI.

## Reference verification

The [verification guide](docs/verification.md) covers enrollment, 20 contrastive training runs, OCR, artwork matching, shortcut checks and the command for a single photograph. Mobile product matching reached 66/66. External blister matching reached 217/265. These scores cannot establish authenticity.

## Brand matching

The [brand matching guide](docs/brand_matching.md) covers the ResNet-18 training and evaluation scripts for 632 labeled package photos. The reported 97.4% test score measures recognition of known products photographed in the same sessions. Counterfeit packaging was outside that evaluation.

## Dataset preparation and training

The packaging classifier and COCO inventory use different inputs. Review the [data guide](data/) before training.

* To index the extracted Roboflow dataset, run `python -m package_analysis.scripts.index_roboflow`. The [dataset inventory](docs/datasets.md) explains the repeated files and images with mixed labels.
* To run the separate Real/Fake archive experiment, put `medicine.zip` in `package_analysis/data/raw/` and run `python -m package_analysis.training.train_screen`. Use `--archive PATH` for another location. The first run may download ResNet weights. The trainer uses the supplied labels, groups similar files and writes results under `package_analysis/evaluation/screening/`.
* To test just this workflow, run `python -m unittest discover -s package_analysis/tests`.

## Packaging images and OCR

Install the project requirements in a fresh environment. EasyOCR uses
`opencv-python-headless`, which provides `cv2`. Install only one OpenCV
distribution per environment. The first OCR call downloads English model
weights to `~/.EasyOCR/model/` by default. Subsequent inference runs locally
on CPU. Preprocessing and dataset tools work without loading the OCR model.

Place JPEGs directly under
`package_analysis/data/raw/images/mobile_captured_drug_packs/` and a single demo
photo at `package_analysis/data/raw/images/test_image.jpg`. Override these paths
with `--image-dir` for dataset commands or `--image` for individual images.

```bash
python -m package_analysis.scripts.build_packaging_manifest
python -m package_analysis.scripts.inspect_packaging_dataset
python -m package_analysis.scripts.test_preprocessing
python -m package_analysis.scripts.test_ocr
python -m package_analysis.scripts.compare_ocr
```

Outputs go to `package_analysis/data/processed/`. The manifest records unreadable
files alongside readable ones. A missing, empty or entirely unreadable
dataset leaves the previous manifest intact. Sampling skips unreadable
JPEGs and reports their filenames. The comparison prints OCR confidence
for both versions of an image. Assess accuracy against transcribed labels.
The verification pipeline uses a separate macOS Vision reader. The earlier brand matching experiment runs separately.
