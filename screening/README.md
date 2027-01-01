# One decision for a tablet, package and spectral scan

This is the first late fusion prototype from section 6 of the technical plan. For one physical tablet and one explicit product claim, each workflow returns evidence. The [decision engine](fusion.py) inspects that evidence after inference. All three underlying models keep their own weights.

**Research use only.** These outputs describe consistency with the enrolled references. Authenticity stays `undetermined` for every outcome. A consistent result cannot establish the contents, dose or safety of a medicine.

[Packaging-guided pill verification](guidance/README.md) is a separate two-input research command. It obtains a claim from a label photo and compares the pill with that product. It does not alter the three-input policy below.

## Try the policy with the data in Git

From the repository root, run the following command. It uses saved image predictions and writes separate reports for the real datasets and simulated decisions. It needs no model downloads.

```bash
python -m screening.replay
```

The [unpaired replay](evaluation/unpaired.json) covers 675 pill pairs and 662 package claims. No verified sample ID links a pill pair to its package and an AS7265x measurement. The 54 IDs in the local collection plan are reservations. The source tables contain no acquisitions. The 228-channel laboratory CNNs predict mixture categories and cannot supply an 18-band product match. We did not join independent rows by name, class or position.

| Existing input and claim | Supports claim | Review | Inconclusive |
|---|---:|---:|---:|
| Matched pill faces | 179 | 26 | 20 |
| Random back swap | 1 | 224 | 0 |
| Lookalike back swap | 24 | 191 | 10 |
| Mobile package, correct claim | 66 | 0 | 0 |
| Mobile package, competing claim | 0 | 54 | 12 |
| Blister, correct claim | 175 | 64 | 26 |
| Blister, competing claim | 0 | 265 | 0 |

Each row above measures **one branch**. The pill replay uses the front product as the declared claim, including when another back is substituted. This gives the policy additional information beyond the [original imprint screen](../pill_recognition/docs/imprint_anomaly.md). It sent 29 more lookalike swaps and five more matched pairs to review. Each packaging query contributes two correlated claims. Several photos may show the same physical object.

The full policy sent 824 of these incomplete cases to review and left 513 inconclusive. None could pass with only one input. No three-way accuracy can be estimated. The [simulated report](evaluation/simulated.json) separately exercises all 27 combinations of three evidence states. These are logic checks, never training or accuracy data.

## Decisions and scores

| Decision | Rule |
|---|---|
| `review` | Any usable branch signals an anomaly or product conflict. This includes alerts with other inputs missing. |
| `inconclusive` | No alert, but at least one required input is missing, low quality, ambiguous or unavailable. Check the reported reason and reacquire affected inputs. |
| `consistent` | All three branches independently support the same registered claim. |

Each result includes reasons, observed product IDs, raw measurements where usable, cutoffs, a list of unresolved inputs and a disagreement indicator. Disagreement means at least one branch supports the claim and another raises an alert.

- **Pill (35%).** [V12 with imprint checks](../pill_recognition/scripts/screen_imprint.py) compares both faces. High anomaly scores trigger review. A confident different ID also triggers review. A weak identification without an alert stays unresolved.
- **Package (25%).** The [V2 verifier](../package_analysis/scripts/verify_interior.py) uses the standard mobile or Pharmassist gallery, without the expanded enrollment. Higher similarity supports the claim. The native uncertainty band of 0.025 on either side of the cutoff remains in effect. A different top product outside that band triggers review. The separate experimental foil and OCR inspectors do not vote.
- **Spectrum (40%).** The [AS7265x workflow](../spectral_analysis/sensor.py) uses five calibrated scans. A different CNN product or distance above the 95th percentile of matched validation distances triggers review. Missing calibration data cannot produce support.

The weights are illustrative values from the plan. They affect the descriptive index only. A high average cannot override a conflict. For example, the plan's simulated 88, 92 and 35 produce an index of 67.8 and a **review** for the spectrum.

[Validation scales](evaluation/scales.json) use 221 matched pill pairs and 52 clean mobile package validation photos. The package scale transfers to blisters without fitting to blister test results. Sensor training stores the median matched distance from the validation tablets. Each raw cutoff maps to 50 and each matched median to 75 by linear scaling, clipped to 0–100. The index is a weighted mean, never a probability. We withhold it when a score is unavailable or the predicted identity conflicts with the claim. Actual cutoffs and observed IDs determine the decision. No weights were learned on joined examples.

## Run one linked case

1. Copy the [empty templates](templates/) into an ignored local folder. Keep existing measurements if you already have a field kit. Add the missing catalog file and optional trial columns only.
2. Enter a reviewed mapping in `catalog.csv` for each exact product variant. Use the sensor's product ID, ePillID gallery ID, package name and gallery (`mobile` or `pharmassist`). Check manufacturer, strength, formulation and market before linking. Ambiguous mappings are rejected. Leave unavailable image mappings blank. No cross-catalog product correspondences are assumed or supplied.
3. In `specimens.csv`, link each physical sample to its original package. In `photos.csv` and `packages.csv`, use the corresponding IDs, distinct capture IDs, image paths relative to the kit or absolute paths, and `qc=pass` for reviewed captures. Choose one pair and panel before looking at scores. Provide their IDs when multiple captures exist. The screen ignores the tablet's true product label and authenticity metadata.
4. Prepare the [pill gallery and weights](../pill_recognition/docs/imprint_anomaly.md#run-on-a-pair), [V2 package features](../package_analysis/docs/generalization.md#reproduction) and [sensor training kit](../spectral_analysis/README.md#as7265x-field-kit). Fill `spectral_readings.csv` with dark, white and sample readings. Use measured QC limits for the instrument. Retrain older sensor checkpoints to add the validation median and split record.

```bash
KIT=screening/data/raw/kit
# For a new collection only
mkdir -p "$KIT"
cp -n screening/templates/*.csv "$KIT/"
```

After collecting and splitting the data, train the sensor once on the full kit. Keep the same QC settings for later inference. Set the variables below from your actual controls and catalog.

```bash
python -m spectral_analysis.sensor "$KIT" \
  --min-span "$MIN_SPAN" --saturation "$SATURATION" --max-sd "$MAX_SD"

python -m screening.screen "$KIT" --sample-id "$SAMPLE_ID" --claim "$PRODUCT_ID" \
  --pair-id "$PAIR_ID" --package-image-id "$PANEL_ID" \
  --min-span "$MIN_SPAN" --saturation "$SATURATION" --max-sd "$MAX_SD"
```

For new acquisitions, use a separate inference kit with the same catalog and instrument settings. Keep the trained reference files and sensor checkpoint together. The default model directory is `spectral_analysis/data/processed/sensor/`. Pass `--model-dir` to use a different directory. An unknown sample or catalog claim is inconclusive. Labeled quality checks and IDs depend on the integrity of the collection records.

## Measure the contribution of each input

Populate `challenges.csv` with held-out trials using the same original package, varying the claimed product. Provide unique trial IDs, `split=test`, a unique sample and claim combination, and `expected_consistency` of 1 for the correct catalog claim or 0 for a different claim. Specify pair and panel IDs for repeated captures. These are consistency trials. They do not supply authenticity labels.

```bash
python -m screening.evaluate "$KIT" \
  --min-span "$MIN_SPAN" --saturation "$SATURATION" --max-sd "$MAX_SD"
```

The [evaluation](evaluate.py) checks the original sensor split, rejects shared groups, packages and product lots across partitions, and compares all seven nonempty modality subsets on the same test trials. It reports counts, coverage, mismatch detection, false alerts on matched claims and correct decisions divided by **all** trials. It keeps unresolved cases in the denominators. Scores from multiple claims on the same specimen are correlated. The command rejects empty test sets and does not fit anything.

To regenerate the image scales after changing models, rebuild the corresponding validation and test predictions and standard V2 feature cache first, then run `python -m screening.calibrate` and `python -m screening.replay`. Run `python -m unittest discover -s screening/tests -v` to check behavior. Synthetic sensor readings in tests exercise software only.

The next experiment needs independently collected, linked specimens and new lots. Once enough groups exist, fit a logistic regression on out-of-fold predictions with each specimen and its related packages and lots kept together. Reserve a separate, untouched test set to compare that learned model with this rule and each individual input.
