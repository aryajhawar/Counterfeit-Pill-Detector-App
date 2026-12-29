# Packaging analysis (Veralytix)
 
This branch holds the packaging model for Veralytix, a low-cost screening app for counterfeit medication. The packaging model looks at a photo of a medicine box or tube and checks whether it looks like the reference photos of the product it claims to be.
 
It is one input to the final decision, not a verdict. A packaging match does not show that the pills inside are real, and the model can only judge products it has reference photos for.
 
## How it works
 
1. A ResNet-18 (pretrained on ImageNet) turns each photo into an embedding.
2. It was fine-tuned with a triplet loss, so photos of the same product land close together and different products land far apart.
3. At screening time, the new photo is compared with a few reference photos of each product. The highest cosine similarity is the match score.
4. A low best score means **Not evaluated**: no reference looks like this package.
 
Training uses random rotation, cropping and color changes so that the model relies on the box design rather than the background or the angle.
 
## Data
 
Photos come from the [Mobile-Captured Drug Packs](https://data.mendeley.com/datasets/bsmy5jjysy/3) dataset on Mendeley (about 2,000 phone photos of 166 packages). It has no labels, so we made our own:
 
- OCR (EasyOCR) read the text on every photo.
- We picked product names from the printed brand names and grouped photos by them (`group_by_name.py`, `split_by_brand.py`).
- We checked the groups against contact sheets by hand and fixed mislabeled folders.
 
The result is `data/packaging/labels.csv`: 632 photos of 22 products. Some products have few photos (about 22 for ciprofloxacin and metronidazole), so their scores are noisy.
 
The photos themselves are not in this repository. Download the dataset and put the JPEGs in `data/packaging/raw/images/mobile_captured_drug_packs/`.
 
We did not use the Kaggle "Fake vs Real Medicine" images. Other projects that used it found that file format, image size and border pixels predict the label, so a model can score highly there without learning anything about counterfeits.
 
## Results
 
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
 
Use Python 3.11 and `pip install -r requirements.txt`, plus `easyocr` for the OCR scripts. Run everything from the project root. CPU is enough; training took about 30 minutes.
 
```
python scripts/build_packaging_manifest.py        # index the photos
python scripts/group_by_name.py                   # OCR, then group by name (fill in NAMES, run twice)
python scripts/split_by_brand.py                  # split ingredient folders by brand
python scripts/folders_to_labels.py               # sorted folders -> labels.csv
python scripts/baseline_match.py                  # untrained baseline
python scripts/train_packaging.py                 # fine-tune, saves weights/packaging_resnet.pth
python scripts/eval_packaging.py                  # scores the test photos (run once)
```
 
Weights and `data/packaging/processed/` are ignored by Git.
 
## Still to do
 
- Choose the Not evaluated cutoff on the validation photos.
- Test on photos from new phones and backgrounds, plus altered mock-ups.
- Move the final matching code into `package_analysis/reference_matching.py` and connect it through `pipeline.py` (both are empty placeholders now).
- Use OCR to check printed text such as name and strength against the claimed product.
 
