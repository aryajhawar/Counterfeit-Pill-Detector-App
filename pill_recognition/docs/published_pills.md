# Public pill photo pilot

**The 90% goal remains unverified.** A classifier trained on 14 published examples agreed with 4 of 6 held-out agency labels (66.7%). It missed one of three labeled counterfeits and flagged one of three labeled authentic examples. Both errors were in the FDA Adderall comparison. No model was exported or connected to the screening command.

| Source withheld from fitting | Published product | Authentic example | Counterfeit example |
|---|---|---|---|
| DEA | Xanax | Correct | Correct |
| DEA | Oxycodone | Correct | Correct |
| FDA | Adderall | False alarm | Missed |

The denominator is six illustrations, and one changed decision moves the result by 16.7 percentage points. A correct chemical composition, manufacturer provenance, and physical sample identity cannot be inferred from a figure. In particular, some agency pictures show multiple tablets. The [DEA laboratory summary](https://www.dea.gov/counterfeit-pills) also documents visually indistinguishable counterfeits.

## Where each example came from

* **Training.** [Friedman et al., 2023, Figure 3](https://www.drugcheckinglosangeles.com/downloads/pubs/1-s20-S0376871623010578-main.pdf#page=5), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study used immunoassay strips or FTIR to identify unexpected psychoactive ingredients. Six examples were classified as counterfeit. For eight controls the authors could not establish an inconsistency and described them as presumed authentic. The code extracts two views per row and label, masks the tablet interiors and resizes them. It omits empty cells, captions and the colored class backgrounds. Low resolution, residual tint and differences in photography can still bias predictions.
* **External comparisons.** [DEA image guide](https://www.dea.gov/onepill/images) and [DEA photo album](https://www.flickr.com/photos/190205961%40N07/albums/72157719245180132/). The program uses seven photos for four comparisons. One authentic oxycodone photo shows two tablets together. Four other photographs were excluded as alternate presentations. Public titles are agency labels and do not supply physical sample IDs.
* **External comparisons.** [FDA Adderall album](https://www.flickr.com/photos/fdaphotos/sets/72157629956210392/) provides two comparison images. The [FDA warning](https://downloads.regulations.gov/FDA-2014-N-0504-0003/content.pdf#page=2) describes lab findings. The available authentic image measures just 194 by 94 pixels and the counterfeit picture includes multiple views. Four additional [FDA photos](https://www.flickr.com/photos/fdaphotos/albums/72157625426153869/) show blister packaging and were excluded.
* **Other candidates.** [CapCure Neozep](https://universe.roboflow.com/capcure/counterfeitneozeptablet) lists detection classes without sample verification or pair descriptions. [Puglia et al.](https://www.sciencedirect.com/science/article/abs/pii/S0731708521004477) used authentic and counterfeit tablet images, but I could not locate a public download with paired specimens. ePillID provided the frozen model and gallery only. No product mismatch was labeled counterfeit.

## Reproduction

Use the existing repository environment, V12 checkpoints and ePillID gallery. From the project root run

```bash
.venv/bin/python -m pill_recognition.scripts.prepare_published_pills --download
.venv/bin/python -m pill_recognition.training.evaluate_published_pills
```

[Source URLs and SHA-256 checksums](../data/annotations/published_pill_sources.csv) identify the original files in `pill_recognition/data/raw/authenticity_sources/`. Omit `--download` for offline use. The [preparation script](../scripts/prepare_published_pills.py) stores the manually reviewed outlines, which are specific to these images. The generated `pill_recognition/data/processed/published_pills/examples.csv` links all 40 model inputs to the original files. It deliberately uses a separate format from the [verified specimen manifest](../data/annotations/pill_authenticity_template.csv).

The [pilot](../training/evaluate_published_pills.py) fits a regularized, class-weighted linear classifier on the frozen V12 comparisons to the top two references and their ranking gap. Only training rows determine normalization and weights. A fixed zero logit threshold avoids selecting a cutoff on six external examples. No test examples were used for tuning. The [report](../evaluation/screening/published_pills/pilot.json) includes the predictions and model file hashes. The field `comparison` means the model assigned the control class. It gives no assurance of authenticity.

## How to pursue verified data

The [MedSnap evaluation](https://www.medrxiv.org/content/10.1101/2020.05.06.20093427v3) says supporting data are available from the corresponding author upon reasonable request. It is unclear whether they can share raw paired images or the evidence behind individual labels. The [draft request](medsnap_data_request.md) has not been sent.

Before estimating accuracy, obtain independent verification for both classes and match the two views to the same physical specimen. Keep batches, related captures and verification records together in one split. Use a new external test set after any model changes. Report sensitivity, specificity, independent sample counts and abstentions alongside accuracy. See the [training guide](pill_authenticity.md).
