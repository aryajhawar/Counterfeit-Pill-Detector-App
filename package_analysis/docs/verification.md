# CNN 2 reference-based packaging verification

The research question is whether a photograph resembles an enrolled product. The gallery uses product labels from research photos. No laboratory-confirmed or manufacturer-verified authenticity labels were available. **A consistent result cannot establish what is inside a package or whether the medicine is safe.** Wrong-product examples measure mismatches between products. They do not measure counterfeits of the same product.

## Frozen results

| Evaluation | Top-1 product retrieval | Binary claim accuracy | False accepts | False rejects |
|---|---:|---:|---:|---:|
| Mobile validation, 3 products | 52/52 | 104/104 | 0 | 0 |
| Mobile test, 3 products | 66/66 | 132/132 | 0 | 0 |
| Realme 6 subset of mobile test | 10/10 | 20/20 | 0 | 0 |
| Independent Pharmassist blisters, 53 products | 217/265 (81.89%) | 434/530 (81.89%) | 7 | 89 |

Each query contributes one matching claim and the highest-scoring other product in its gallery. The resulting equal class counts give balanced accuracy. False accepts count incorrect claims that pass and false rejects count matching claims that fail. The photos and claims are correlated. In particular, three test products are too few to support a general 95% claim. The external result misses the target.

The CLI uses three outcomes. Within 0.025 of the validation threshold, or when localization fails, the result is **Inconclusive**. An unenrolled claim is also inconclusive. Higher scores are **Consistent**, lower scores **Suspicious**. The score is a similarity measure. On mobile all decisions were correct. On the external set, 171 matches were consistent, 81 suspicious and 13 inconclusive. Of the wrong claims, 256 were suspicious, seven consistent and two inconclusive. Counting inconclusives as unresolved gives 427/530 (80.57%) correct over all claims.

Review [all runs](../evaluation/verification/validation.json), [metrics](../evaluation/verification/results.json), [mobile predictions](../evaluation/verification/test_predictions.csv), [external predictions](../evaluation/verification/external_predictions.csv) and the [image manifest](../evaluation/verification/manifest.csv).

## Sources and partitions

* Esraa Abdelmaksoud, Ahmed Gadallah and Ahmed Asad, [Mobile-Captured Drug Packs v3](https://data.mendeley.com/datasets/bsmy5jjysy/3). We matched the repository's [632 hand-reviewed product labels](../data/labels.csv) to the archive. The seeded split keeps 16 products for training, three for validation and three for testing. Lamifen has only three images and stays in training. Test products are carbamide, congestal and flumox. Numeric filenames supply enrollment photos, with one fallback for lamifen. Other photos supply queries. The test products have Samsung enrollment views and separate query views. Realme 6 was excluded from projection fitting, leaving 401 training images. This is a training holdout for that device. Validation can include that device.
* Kapilesh N, Tharaka P, Eesha C, Rekha D and Bhargavi R, [Pharmassist v1](https://data.mendeley.com/datasets/zbnhmbbymd/1). We sampled the first ten original files per product in SHA-256 path order and allocated five to enrollment and five to queries. All 53 classes participate. The published augmentations are excluded. No Pharmassist data entered model fitting, selection or calibration.
* Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Locally retained copies were selected, reoriented, resized, re-encoded and cropped. The repo includes derived manifests, head weights and results. No original archives, photos, OCR transcripts or private identifiers are needed in Git.
* The project Roboflow COCO index supplied **localization boxes only**. A visual spot check found repeated views and multi-object layouts. Single-box images with unique hashes and no cross-split duplicate flags yielded 269/28/11 examples for proposal selection, validation and testing. [Mean test box IoU was 0.893](../evaluation/verification/boundary.json). This small check does not measure pixel-mask quality on either evaluation collection.
* The Real/Fake medicine.zip archive stays excluded because of the format and duplication problems in the supplied plan.

**Important split limitation.** Products are disjoint for fitting, selection queries and test queries. As in retrieval systems, the entire 22-product mobile gallery is enrolled for validation and testing, including reference photos for held-out products. The projection never fits those products. The gallery supplies matching candidates, reference text statistics and local descriptors. The sources lack reliable physical specimen, session and lot identifiers. Different views may show the very same package. Product labels may also combine variants. The [perceptual hash audit](../evaluation/verification/enrollment.json) found no query within four of 63 bits of a reference. It cannot rule out shared boxes. The required next benchmark needs independently verified specimens across lots, sessions, sites and devices, including same-brand dosage swaps and confirmed counterfeits.

## Model and shortcut checks

1. Generate quadrilateral proposals from edges and color differences at the perimeter. Rank them using weights selected on training boxes. Rectify perspective, replace exterior pixels with padding and standardize JPEG encoding. These approximate masks can include hands, sides and surrounding material.
2. Use the existing PackagingScreen ImageNet ResNet-18 encoder with frozen weights. Average two rotations. Train a projection with batch-hard triplet loss on training products, alternating neutral and randomly colored padding. File size, camera and filename never enter the scorer.
3. Compare 800-pixel-wide crops with RootSIFT. Require geometrically consistent matches with spatial spread. This provides local artwork and typography evidence. It cannot validate individual security markings, logo authenticity or barcode placement without labeled regions.
4. Run macOS Vision text and barcode recognition at four orientations. Fit character n-gram IDF on the enrolled reference text. Missing text yields zero textual support. The CLI also compares the claim name, explicit ingredient, dosage, manufacturer, lot, expiry and barcode fields when readable. These heuristic fields are for review. Unreadable fields remain unknown. No transcription benchmark or trusted serial-number registry was available.
5. Take the best reference per product within each evidence source. Each of 20 trials trains a new projection for 28 epochs. Tune a binary threshold on validation and select by balanced accuracy, then top-1 accuracy and then the tenth percentile of the correct-minus-strongest-incorrect score. Run 20 selected a 192-dimensional projection with a 0.35 margin. Final scores weight visual similarity 20%, artwork 55% and OCR 25%. Visual similarity blends the original encoder (55%) and projection (45%). The [checkpoint](../evaluation/verification/selected.npz) includes the projection, centering vector, weights and threshold.

| Diagnostic on identical claim pairs | Mobile | External |
|---|---:|---:|
| Metadata only | 54.55% | 49.81% |
| Estimated background only | 58.33% | 56.04% |
| Outer ten pixels only | 71.21% | 58.11% |
| Cropped ResNet alone | 85.61% | 66.79% |
| Local artwork alone | 99.24% | 83.02% |
| OCR alone | 75.00% | 53.21% |

Controls compare nearest references with calibration on mobile validation only. Metadata uses log dimensions, byte size and camera equality. Border and background controls use frozen image embeddings. Border pixels may contain package fragments, and the mask silhouette may identify products. **The mobile border result is a shortcut warning.** The combined model also trailed local artwork alone externally. These findings argue against deploying the model as a general verifier.

Changing only padding preserved all binary decisions. A stronger [background stress test](../evaluation/verification/replacement.json) replaced estimated surrounding pixels with synthetic colors before rerunning localization, OCR and matching. Top-1 predictions stayed the same for 98.48% of mobile and 81.13% of external queries. Binary decisions on the original claims stayed the same for 98.48% and 93.96%, respectively. These interventions rely on estimated masks and cannot remove all real backgrounds.

## Rebuild

Use the repository Python environment, macOS Vision and Swift command-line tools. Run from the repository root. The setup below expects the existing [Roboflow index](datasets.md) and export. The checked-in boundary weights can be used if that dataset is unavailable. Rebuild in a fresh local cache when changing preprocessing or OCR. Hardware, Vision versions and approximate nearest-neighbor searches can affect scores.

```bash
mkdir -p package_analysis/data/raw/pharmassist package_analysis/data/processed/verification
curl -fL --retry 2 -o package_analysis/data/raw/mobile_3.zip https://data.mendeley.com/public-api/zip/bsmy5jjysy/download/3
curl -fL --retry 2 -o package_analysis/data/raw/pharmassist/raw_v1.zip https://data.mendeley.com/public-api/zip/zbnhmbbymd/download/1
python -m package_analysis.training.fit_boundary
swiftc package_analysis/scripts/read_pack.swift -o package_analysis/data/processed/verification/read_all
for source in mobile pharmassist
do
  python -m package_analysis.training.pack_data "$source"
  python -m package_analysis.training.pack_crops "$source" crop ocr
  python -m package_analysis.training.pack_features "$source"
done
python -m package_analysis.training.train_verification
python -m package_analysis.scripts.audit_enrollment
python -m package_analysis.scripts.stress_verification
```

## Check one image

With the prepared local galleries and compiled reader in place, use a catalog product ID from the manifest. The command reads an entire box or blister face, up to 32 MP. It prints a JSON assessment and evidence. It never certifies authenticity.

```bash
python -m package_analysis.pipeline --image package.jpg --claim carbamide
python -m package_analysis.pipeline --gallery pharmassist --image blister.jpg --claim Zofer
```
