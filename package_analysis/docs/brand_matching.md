# Packaging analysis (Veralytix)

The packaging model looks at a photo of a medicine box or tube and checks whether it looks like the reference photos of the product it claims to be.

This is one input to the final decision. A packaging match does not show that the pills inside are real, and the model can only judge products it has reference photos for.

## How it works

1. A ResNet-18 (pretrained on ImageNet) turns each photo into an embedding.
2. It was fine-tuned with a triplet loss, so photos of the same product land close together and different products land far apart.
3. At screening time, the new photo is compared with a few reference photos of each product. The highest cosine similarity is the match score.
4. A proposed **Not evaluated** result would flag low scores once a cutoff is chosen.

Training uses random rotation, cropping and color changes so that the model relies on the box design rather than the background or the angle.

## Data

Photos come from the [Mobile-Captured Drug Packs](https://data.mendeley.com/datasets/bsmy5jjysy/3) dataset on Mendeley (about 2,000 phone photos of 166 packages). It has no labels, so the team created labels.

- OCR (EasyOCR) read the text on every photo.
- We picked product names from the printed brand names and grouped photos by them (`group_by_name.py`, `split_by_brand.py`).
- We checked the groups against contact sheets by hand and fixed mislabeled folders.

The result is `package_analysis/data/labels.csv`: 632 photos of 22 products. Some products have few photos (about 22 for ciprofloxacin and metronidazole), so their scores are noisy.

The photos themselves are not in this repository. Download the dataset and put the JPEGs in `package_analysis/data/raw/images/mobile_captured_drug_packs/`.

We did not use the Kaggle "Fake vs Real Medicine" images. Other projects that used it found that file format, image size and border pixels predict the label, so a model can score highly there without learning anything about counterfeits.

## Results reported on the packaging branch

| Method | Photos | Top-1 accuracy |
|---|---|---|
| Pretrained ResNet-18, no training (first labels, ingredient names) | 126 val | 66.7% |
| Pretrained ResNet-18, no training (labels by brand) | 128 val | 68.0% |
| Fine-tuned, best epoch of 12 | 128 val | 100% (chosen on this set, so optimistic) |
| Fine-tuned, final check | 117 test | 97.4% (114/117) |

Match scores on the test photos:

| | Mean | Min | Max |
|---|---|---|---|
| Product in the references | 0.972 | 0.743 | 0.998 |
| Product removed from the references | 0.633 | 0.399 | 0.950 |

The two ranges mostly separate, which suggests a cutoff can tell known from unknown packages. The cutoff has not been chosen yet. It should be picked on the validation photos, not the test photos.

## Limits

- **Same boxes, same day.** The split is by file order within each product. The test photos are all `IMG_` files, mostly a different capture batch from the training photos, but they show the same boxes in the same sessions and on the same colored backgrounds. The 97.4% is therefore likely higher than what we would see on a new phone and new backgrounds.
- **Only 22 products.** Accuracy on a new brand, country version or redesign is unknown.
- **No counterfeit packaging was tested.** "Product removed from the references" imitates an unfamiliar medicine, not a fake. Photos of altered boxes (changed text or colors) are still to do.
- **A match is not safety.** Counterfeiters can copy packaging. A high score should never make a suspicious pill look safe.
- Results here use a single training run with one random seed.

## Reproduce

Run the following commands from the repository root after installing the project requirements and placing the photos in the directory above. The checked-in labels already include manual review. Training and baseline evaluation regenerate the split file from those labels.

```bash
python -m package_analysis.scripts.baseline_match
python -m package_analysis.training.train_packaging
python -m package_analysis.scripts.eval_packaging
```

The training script saves `package_analysis/weights/packaging_resnet.pth`. The baseline and evaluation scripts save reports under `package_analysis/data/processed/`. Git ignores these local outputs. The original training run took about 30 minutes on CPU.

To rebuild the labels from scratch, run the following commands in a separate checkout with the same images. Review and correct the sorted folders before running the last command, which replaces the checked-in labels.

```bash
python -m package_analysis.scripts.build_packaging_manifest
python -m package_analysis.scripts.group_by_name
python -m package_analysis.scripts.split_by_brand
# Review the groups manually before exporting.
python -m package_analysis.scripts.folders_to_labels
```

## Still to do

- Choose the Not evaluated cutoff on the validation photos.
- Test on photos from new phones and backgrounds, plus altered mock-ups.
- Move the final matching code into `package_analysis/reference_matching.py` and connect it through `pipeline.py` (both are empty placeholders now).
- Use OCR to check printed text such as name and strength against the claimed product.
