# CNN 3 · Pharmaceutical spectra

The 1D CNN flagged **455 of 600** lactose-diluted TopCare scans and **0 of 201** unmodified scans. It missed nearly three quarters of the mildest dilutions. The 18-channel AS7265x workflow still needs measured tablet data. These experiments cannot establish authenticity, dosage or safety.

![Flags by lactose fraction and cross-brand confusion matrix](evaluation/brand.png)

## Cross-brand evaluation

We used the [public formulation study](https://github.com/aawotund/Discrimination-of-substandard-and-falsified-formulations-from-genuine-drugs-using-NIR-and-ML/tree/ae6c6de25a7e45c4c77d5b36f516bda8676416e8) and its label definitions. The branded series has 2,001 scans. Any addition of lactose counts as a positive. Train on Tylenol Regular Strength and Extra Strength (800), validate on Tylenol Rapid Release (400) and test on both TopCare products (801). The split holds out an entire brand. Only spectra enter the models. Repeated scans may come from a single preparation and the files lack reliable lot and physical tablet IDs. The 801 scans cover **eight formulation groups**, so scan-level metrics have limited precision for predicting new products.

| Model | Accuracy | Balanced accuracy | Dilutions flagged | False alerts |
|---|---:|---:|---:|---:|
| CNN trial 16 | 81.90% | 87.92% | 455/600 | 0/201 |
| Random forest | 85.77% | 89.51% | 492/600 | 6/201 |
| SVM | 82.90% | 87.59% | 469/600 | 6/201 |
| MLP | 82.52% | 87.18% | 467/600 | 7/201 |

Trial 16 reached 99.33% balanced accuracy on validation. This failed to carry over to a new brand. The CNN caught 400/400 scans with 50% or 90% lactose. At 10% it caught 2/100 Extra Strength and 53/100 Regular Strength [scans](evaluation/brand_groups.csv). The fixed random forest found 37 more positives overall at the cost of six additional alerts. The next evaluation should use new lots, independently prepared mild dilutions and additional brands. Treat TopCare as a known benchmark going forward.

## Separate mixture challenge

The source labels the binary acetaminophen series by **molar fraction**. Below 90% is positive. This differs from the branded series, where adding 10% lactose by mass already counts. We kept separate models. Of 900 binary scans, 600 trained the model and 300 validated it. Validation held out the 90% and 50% acetaminophen mixtures with lactose and the 10% acetaminophen mixture with ascorbic acid.

Trial 7 reached 100% balanced accuracy on validation and **8/10** on the [named mystery samples](evaluation/mixture_groups.csv), using at least five positive votes in ten scans for an alert. All four models got 80/100 scans right. The CNN flagged five of seven below-threshold samples and none of three controls. It missed both isoniazid-containing samples D and H. Isoniazid was absent from training. Some other mystery recipes recur in the development set. Physical independence cannot be established from the files. The CNN also flagged 400/400 ternary scans across four formulations. This last set contains only positives and measures sensitivity alone.

## Reproduce the experiments

Use the repository environment and run from its root. The [manifest](sources.json) specifies the public files and SHA-256 checksums. Raw data stay local. See the [source license](LICENSE-Awotunde.txt) for the formulation study.

```sh
python -m spectral_analysis.sources
python -m spectral_analysis.replay
python -m spectral_analysis.tablets
python -m spectral_analysis.benchmark
python -m spectral_analysis.plot
python -m unittest discover -s spectral_analysis/tests
```

Replay checks both frozen NumPy checkpoints against [held-out metrics](evaluation/held_out.json) and per-group predictions. Running the benchmark retrains and replaces these artifacts. The model loader requires the same task and ordered wavelength grid. Training used CPU PyTorch 2.16.0, NumPy 2.4.6, pandas 3.1.2, SciPy 1.17.1 and scikit-learn 1.9.1. Other environments may produce different fits.

Each of [20 configurations](evaluation/validation.csv) runs on both tasks. Five preprocessing choices combine with four first-layer width and kernel pairs (8/3, 16/5, 16/9, 32/5). Choices are raw, per-scan standard normal variate (SNV), Savitzky–Golay smoothing, first derivative and SNV followed by first derivative. The filters use 11 points and degree two in channel order. Each model standardizes features using training data alone. Two convolution layers feed pooled wavelength regions to a dropout classifier. Training uses 24 epochs, seed 2026, class weighting and AdamW. Select by validation balanced accuracy, then log loss. Freeze both CNNs before test scoring. Trial 0 rows represent fixed comparisons on standardized raw spectra. The held-out scores do not affect model selection.

## Local tablet data

The existing [OpenMV tablet file](https://openmv.net/info/tablet-spectra) matched all 460 test rows of the [2002 NIR Shootout archive](https://eigenvector.com/wp-content/uploads/2019/06/nir_shootout_2002.mat_.zip) within 0.000005. The script checks row order and precision before using the published assay column. It uses instrument 1 only, so the second instrument never supplies extra training copies. A fresh clone uses the original full-precision archive if the local CSV is absent.

An eight-component partial least squares regression fit on 155 calibration tablets gave [test MAE 3.96 and R² 0.864](evaluation/tablets.json) in the source assay scale, compared with MAE 12.02 for the calibration mean. On the narrower 40-tablet validation set it performed worse than the mean (MAE 4.62 vs 2.62, R² −3.99). This is a separate regression check on 650-channel transmission measurements. The local IMEC archive contains one unlabelled visible scene. We [summarized its 16 bands](evaluation/vis_scene.csv) without assigning pill labels to pixels. Both local inputs are optional under `pill_recognition/data/raw/spectral_pilot/`.

## AS7265x field kit

The technical plan calls for 18 bands from 410 to 940 nm. The public formulation study measures 228 channels from 900.81 to 1700.98 nm. Only the 940 nm channel center lies in that interval. No interpolation or conversion to sensor training data was attempted. The existing kit had headers only. There is no measured sensor accuracy or paired image fusion result yet.

1. Copy the [CSV templates](templates/) to `spectral_analysis/data/raw/kit/` or use the existing field-kit directory. Start with three to five fully specified products and at least three independent lots per product. Aim for 40 tablets per product. Use stable product, lot, package, group and physical sample IDs shared with the two image workflows. Reserve entire lots and related groups for `train`, `validation` and `test`, aiming for 70/15/15 where lot sizes permit. Include every product in every split. Use traceable reference products for training. The label is product ID. Authenticity metadata never supplies a target.
2. Export raw readings from the microcontroller to the named CSV columns. Collect dark and white rows with blank sample IDs. Use a fixed sensor, chamber, illumination, gain, distance, units, integration time and firmware. Reference each scan to the correct dark and white IDs from the same session. Monitor drift and renew references when needed. Use unique reading IDs and `qc=pass` only after inspection. Reposition each tablet between the five sample rows numbered 1 through 5.
3. Measure the minimum reliable white-minus-dark span, saturation cutoff and maximum repeat SD on instrument controls before evaluation. Span and saturation use raw units. SD uses relative reflectance. Set the shell variables below to those limits. The program rejects invalid batches for reacquisition, computes (sample − dark)/(white − dark) by channel and stores means and sample SDs. Only the 18 means enter classification.

```sh
python -m spectral_analysis.sensor spectral_analysis/data/raw/kit \
  --min-span "$MIN_SPAN" --saturation "$SATURATION" --max-sd "$MAX_SD"
python -m spectral_analysis.sensor spectral_analysis/data/raw/new_batch \
  --min-span "$MIN_SPAN" --saturation "$SATURATION" --max-sd "$MAX_SD" --claim "$PRODUCT_ID"
```

Training writes per-tablet statistics, held-out confusion matrices, validation rankings, CNN weights and references under `spectral_analysis/data/processed/sensor/`. The fixed 18-band CNN, SVM, random forest and 64/32-unit MLP are compared separately. The claim command uses the CNN regardless of the comparison ranking. It needs only the new readings with their references. Use one claimed product per batch.

A review flag means either the CNN disagrees with the claim or the root mean square standardized distance to the claimed training centroid exceeds the validation 95th percentile of matched distances. This percentile does not guarantee a 5% false alert rate. The report evaluates that same rule on matched test tablets and all alternate catalog claims. Simulated swaps measure product consistency. An unflagged tablet provides no guarantee of authenticity.
