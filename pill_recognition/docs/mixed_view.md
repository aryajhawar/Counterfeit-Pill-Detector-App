# CNN 1 research pilot with single and paired views

**Keep this classifier out of product decisions.** It falsely flagged all five labeled controls across the Brazilian and US agency checks. It missed two of their 15 published counterfeits. The V12 identification and imprint paths, earlier two-photo pilot and fusion workflow are unchanged. A flag is agreement with a learned visual pattern. It cannot establish identity, contents, safety or authenticity.

## What happened

The [20 runs](../evaluation/screening/mixed_view/trials.csv) used four source-held-out development folds each. Trial 11 tied trial 9 on mean balanced accuracy (64.27%) and had slightly lower mean loss (0.65687 vs 0.65798). The selected trial was correct on [18 of 33 development examples](../evaluation/screening/mixed_view/validation.csv), or 54.55%. Each source had the same weight in model selection, so the perfect result on the two Combiart examples had considerable influence. The other three folds averaged just 52.36% balanced accuracy. Selection on these folds makes them optimistic estimates.

| Separate evaluation | Flagged positives | False alarms | Correct | Balanced accuracy |
|---|---:|---:|---:|---:|
| Ortiz, one face | 11/12 | 2/2 | 11/14 (78.57%) | 45.83% |
| DEA and FDA, two views | 2/3 | 3/3 | 2/6 (33.33%) | 33.33% |
| CanTEST, Victoria and Queensland | 7/7 | No controls | Positive-only | Undefined |
| Khuluza, late check | 1/2 | 1/1 presumed control | 1/3 using the presumed label | Too few controls for a useful estimate |

Balanced accuracy averages the counterfeit detection rate and the fraction of controls correctly left unflagged. Flagging every Brazilian example gives 85.71% raw accuracy and 50% balanced accuracy. A diagnostic refit that sees only the nonzero crop silhouette actually did that. On the US agency examples, the silhouette model got 4/6 correct. These small results provide no evidence that the selected model learned reliable material or imprint differences. The agency set had already been seen during [earlier work](dual_view.md) and the previous classifier also scored 2/6. The Ortiz examples were reserved before these trials. The Malawi comparison was located after model selection and scored with the original saved checkpoint. No threshold adjustment followed any evaluation.

See [aggregate metrics](../evaluation/screening/mixed_view/results.json), [individual predictions including the mask control](../evaluation/screening/mixed_view/predictions.csv) and [late single-face and combined scores](../evaluation/screening/mixed_view/late_check.csv). The Jenkins suspect and control both fell below the threshold. They were excluded from binary metrics. No results here estimate accuracy on independent phone photos.

## Inventory and provenance

The [consolidated index](../evaluation/screening/mixed_view/combined.csv) has 66 publication examples and 96 views from 12 source groups. They comprise 27 existing pairs, 36 new single faces and three new type-level pairs. A pair means two depictions associated by a publisher. The photos may show different specimens of the same type. A photo of several tablets does not count as several independent observations.

After quarantining one disputed image, the remaining 65 examples have 41 published counterfeit labels, 14 study or agency controls, nine presumed controls and one suspect. They span several evidence standards. None were independently assayed by this project. The [original inventory](../evaluation/screening/mixed_view/inventory.csv) fixes the trials' input digest. The last three rows of the combined index are used only for the later check.

| Source and figure | Examples | Use and label evidence |
|---|---:|---|
| [Alfarsi et al., Figs. 2–6A](https://pmc.ncbi.nlm.nih.gov/articles/PMC8209214/) | 10 | GSK-supplied genuine and falsified examples for five products. Each has a single view. |
| [Green et al., Fig. 2A](https://pmc.ncbi.nlm.nih.gov/articles/PMC4455085/) | 8 | Five falsified Coartem examples and two depicted controls. CF6 passed the active ingredient check despite other discrepancies and stays excluded. |
| [Yabré et al., Fig. 8](https://pmc.ncbi.nlm.nih.gov/articles/PMC7435840/) | 2 | One tablet per Combiart blister. Plastic and lighting may affect the images. |
| [Friedman et al., Fig. 3 and earlier agency sources](published_pills.md) | 20 | Six counterfeit and eight presumed controls in development. Three counterfeit and three agency controls kept for evaluation. |
| [Public alerts](../data/annotations/dual_view_alerts.csv) | 7 | Positive-only check. See [earlier source notes](dual_view.md). |
| [Ortiz et al., Fig. 1](https://doi.org/10.1590/S1984-82502012000300016) | 14 | A–F and G–L are forensic counterfeit examples. V and T are genuine controls. Local noncommercial evaluation only. |
| [Jenkins et al., Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC9547234/) | 2 | Exploratory. Authors reported a falsified product despite appropriate active ingredient levels and dissolution. We retain the figure's suspect designation. |
| [Khuluza et al., Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC4831186/) | 3 | One front and back per type. N was consistent with the declared ingredients. X and Y contained other ingredients. N is presumed. |

Alfarsi, Green, Yabré, Jenkins and Khuluza articles are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ortiz is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Review original figure credits and permissions before other uses. Local adaptations rotate selected views, crop tablet interiors, mask backgrounds and resize. The repository contains coordinates, source links, checksums and numerical outputs. Original photos and local crops are excluded from Git.

[Single-face annotations](../data/annotations/pill_faces.csv) pin the source bytes and coordinates. The [preparer](../scripts/prepare_mixed_view.py) also pins the late pairs and imports existing [paired sources](../data/annotations/published_pill_sources.csv). Each product in the new data has a common crop geometry across labels. No decoded 224 × 224 BGR pixel hashes repeated. A 63-bit perceptual hash flagged [three pairs at distance five or less](../evaluation/screening/mixed_view/similar.csv). Visual review found a white tablet vs a two-color capsule, M vs 30 imprints, and two low-detail faces of example 09 already kept together. These checks cannot establish unique physical specimens or exclude reuse in encoder pretraining.

## Training and replay

The [model](../models/mixed_view.py) uses frozen V5 ResNet-18 features. The trainable parts are a binary head and, in half the trials, a rank-four pair of 1 × 1 convolutions added inside the last residual block. It averages logits over available views. A single face is processed once. Logits at or above zero flag the example. Scores have no probability calibration.

The [trainer](../training/train_mixed_view.py) crosses five transforms (RGB, gray, contrast-enhanced gray, center RGB and center gray), two adapter settings and two Friedman inclusion policies. Each training source receives equal total weight with equal weight for both labels within it. Each fold uses 24 full-batch AdamW steps with seed 71. The maximum mean balanced accuracy wins, then lowest mean binary cross-entropy, then earliest trial. The winner used contrast-enhanced gray and a convolutional adapter. It excluded the Friedman source with presumed controls from fitting. **The final fit used 19 single faces, 11 positive and eight controls.** The paired examples still informed validation and testing. This is an experimental retraining of the authenticity branch.

From the repository root with the [existing V5 checkpoint](../README.md) and project environment, run the following for local noncommercial research. Omit download flags for cached files. The legacy preparation requires its original PDF extraction dependencies.

```bash
.venv/bin/python -m pill_recognition.scripts.prepare_dual_view --download
.venv/bin/python -m pill_recognition.scripts.prepare_mixed_view --download
.venv/bin/python -m pill_recognition.training.train_mixed_view
.venv/bin/python -m pill_recognition.scripts.check_mixed_view
.venv/bin/python -m pill_recognition.models.mixed_view pill_recognition/data/processed/mixed_view/novidar_X_{a,b}.png
```

The last command accepts one or two 224 × 224 masked pill crops. It outputs a research flag and always leaves authenticity undetermined. The pilot checkpoint stays at `pill_recognition/weights/mixed_view_pilot.pth`. The [replay check](../scripts/check_mixed_view.py) verifies the original scores, compares individual and pooled logits and never trains on the three late examples.

## Search coverage and gaps

The [catalog audit](../evaluation/screening/mixed_view/catalog.csv) records six searches per platform on Kaggle, Hugging Face, GitHub, Zenodo, Harvard Dataverse and DataCite. Twenty-nine requests returned 94 entries before deduplication. Results are first pages, including up to ten Zenodo records per query. Dataverse returned HTTP 403 and one DataCite query timed out after retry. The GitHub searches added “dataset” to the terms. DataCite was filtered to dataset titles. Listing metadata alone cannot establish label quality.

The [literature audit](../evaluation/screening/mixed_view/literature.csv) covers 139 unique open-access Europe PMC records. One search combined counterfeit or falsified with tablets, pills or capsules in titles and abstracts. Another combined falsified medicines, counterfeit medicines or counterfeit drugs with image or photograph. Title filtering selected 49 papers for caption searches, including 11 recovered from the PMC open-data mirror. Twenty-seven had relevant caption keywords. The Ortiz figure was found separately via SciELO. Title, language, indexing, access and caption filters can all miss material.

* [TruMedicines](https://www.kaggle.com/datasets/trumedicines/pharmaceutical-tablets-dataset) describes speckled-pill retrieval and augmented copies. [Electric Sheep Africa](https://huggingface.co/datasets/electricsheepafrica/counterfeit-arv-hiv-medicines) generates tabular records. Neither establishes physical counterfeit photo pairs. Packaging, spectral data and identification galleries remain separate.
* [Fake Med](https://universe.roboflow.com/pill-detection-sl7xn/fake-med) returned access errors on export. [Biogesic](https://universe.roboflow.com/trialbiogesic/testcounterfeitbiogesic-esi7o), [Neozep](https://universe.roboflow.com/capcure/counterfeitneozeptablet) and [AI Medisina](https://universe.roboflow.com/counterfeitdrug/final-aimedisina-ghoiq) lacked sufficient accessible per-sample verification for this audit.
* [NSW detections](https://pmc.ncbi.nlm.nih.gov/articles/PMC12228019/) had a no-derivatives restriction. [Chloroquine photographs](https://pmc.ncbi.nlm.nih.gov/articles/PMC7263564/) had separate photo credits and no matched control source. [MedSnap](https://www.medrxiv.org/content/10.1101/2020.05.06.20093427v3.full) and [Puglia et al.](https://pubmed.ncbi.nlm.nih.gov/34492454/) are candidates for data requests. No outreach was sent.

Before further model selection, collect labeled examples from independent labs or manufacturers, including genuine lots and confirmed counterfeits of the same products under the same camera conditions. Keep all pictures from one specimen and lot together. Reserve a new site and its devices for testing, and compare false alarms and misses against silhouette and background controls.
