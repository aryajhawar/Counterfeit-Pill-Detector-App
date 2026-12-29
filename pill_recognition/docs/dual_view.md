# Dual-view ResNet-18 research pilot

**The classifier missed one of three agency-labeled counterfeits and flagged all three agency-labeled authentic examples.** Do not use it to decide whether a pill is genuine or safe. The [DEA laboratory summary](https://www.dea.gov/counterfeit-pills) documents counterfeits that visually resemble approved medicines. Verified accuracy on phone photos is unknown.

## What the pilot measured

The [results](../evaluation/screening/dual_view/pilot.json) include the individual predictions, dataset digest and encoder digest. The two evaluation sets answer different questions.

| Source | Role | Result |
|---|---|---|
| Friedman study and CanTEST | Fit the head | 8 presumed authentic and 10 labeled counterfeit examples |
| DEA and FDA | Agreement with published labels | 2/6 correct (33.3%), 2/3 counterfeits flagged, 0/3 authentic examples cleared |
| Victoria and Queensland | Additional positive-only check | 3/3 flagged, no controls to measure false alarms |

The model flagged eight of nine evaluation pairs. The three extra detections give little evidence of discrimination given the high false-alarm rate. The six agency examples also appeared in the [original V12 pilot](published_pills.md). They are excluded from fitting but have been seen during project development. Reserve fresh independently verified samples for a final evaluation.

## Run locally

Use the project environment from the repository root. The existing V5 pill identification encoder must be present at `pill_recognition/weights/pill_cnn_metric_v5.pth`. A fresh checkout needs that local checkpoint or a [V5 training run](../README.md). The pilot needs no V12 gallery.

```bash
.venv/bin/python -m pill_recognition.scripts.prepare_dual_view --download
.venv/bin/python -m pill_recognition.training.train_dual_view --pilot
.venv/bin/python -m pill_recognition.scripts.screen_dual_view --front front.jpg --back back.jpg
```

Omit `--download` when rebuilding from cached sources. The generated manifest lives at `pill_recognition/data/processed/dual_view/pairs.csv`. The pilot saves its classifier head in `pill_recognition/weights/dual_view_pilot.pth`. Both paths stay local.

Use tightly cropped still photos of opposite sides of one pill, centered against a dark background. The command accepts JPEG, PNG and WebP, corrects EXIF orientation, pads to 224 × 224 and applies the existing V5 normalization. It rejects exact duplicates and low-detail crops. It cannot check specimen identity, perform automatic pill segmentation or verify that the pill was flipped.

The pilot's `research_class` is either `comparison` or `counterfeit`. The logit is an uncalibrated model score. Actual authenticity remains `undetermined` for either result. The [existing V12 screen](pill_authenticity.md) runs independently.

## Data and label provenance

The [published source inventory](../data/annotations/published_pill_sources.csv) and [crop definitions](../scripts/prepare_published_pills.py) supply the original 20 examples. The eight study controls are presumed authentic. Agency pictures can show multiple pills. The local DEA archive overlaps with these examples. No extra crops from those images were counted as new specimens.

The [alert annotations](../data/annotations/dual_view_alerts.csv) add seven pairs from six files with article links, reported findings, checksums and crop coordinates. Each box gives center x, center y, horizontal radius, vertical radius and optional rotation in degrees. An inset mask removes surrounding text and rulers. These are publication-level labels based on reported unexpected contents.

- CanTEST reported [additional drugs in a white bar](https://theknow.org.au/alerts_warnings/bromazolam-and-clobromazolam-found-in-counterfeit-xanax-sample/), [a substituted M30](https://theknow.org.au/alerts_warnings/protonitazene-found-in-oxycodone-pill-2/) and [two bars without the expected ingredient](https://theknow.org.au/alerts_warnings/ethylflualprazolam-found-in-expected-alprazolam-pills/).
- [Victoria](https://theknow.org.au/alerts_warnings/blue-m30-tablets-containing-extremely-potent-nitazene-opioids/) published two pairs in one figure. [Queensland](https://theknow.org.au/alerts_warnings/fake-oxycodone-tablets-containing-a-strong-nitazene-opioid/) supplied one comparison. Each publication stays in one split. Alternate versions of the same illustrations are excluded.

ePillID and RxImage contain product information without per-specimen authenticity verdicts. The DEA seizure report gives aggregate rates by imprint. None supplies binary ground truth for these photos. Capture conditions, resolution, product mix and publication style vary by source and may predict the labels. CanTEST supplies only positives. The training set has no independently verified genuine controls.

## Model and evaluation

A single frozen [PillCNN](../models/pill_cnn.py) encodes both faces. The [new head](../models/dual_view.py) concatenates two normalized 512-dimensional embeddings, applies a 128-unit layer, ReLU, 30% dropout and a binary output. Averaging the two face orders makes evaluation invariant to swapping the photos. Freezing the backbone and its batch statistics limits the number of learned parameters on 18 training pairs.

The [trainer](../training/train_dual_view.py) uses weighted binary cross-entropy and AdamW for 40 epochs with seed 42. The pilot fixes the threshold at zero. Neither evaluation set selects weights or thresholds. Test photos never enter optimizer steps. The checks catch duplicate normalized images and source reuse across roles, but near-duplicates still require manual review.

## Train with documented specimens

Use the [verified manifest template](../data/annotations/pill_authenticity_template.csv) and follow the [evidence and grouping rules](pill_authenticity.md#training-on-verified-samples). Collect both classes for the same products and doses under comparable phone and lighting conditions. Review evidence manually. Keep physical pills, related captures, lots and verification records together. Aim for the plan's 70/15/15 split by group with both classes in every split. Hold back independent lots and phones for testing.

```bash
.venv/bin/python -m pill_recognition.training.train_dual_view \
  --manifest pill_recognition/data/raw/verified/pairs.csv
.venv/bin/python -m pill_recognition.scripts.screen_dual_view \
  --front front.jpg --back back.jpg --checkpoint pill_recognition/weights/dual_view_verified.pth
```

This mode uses only the supplied manifest. It chooses a threshold by validation balanced accuracy, refuses export without validation separation and writes a separate local checkpoint and JSON report. Review test sensitivity, specificity, errors and independent group counts alongside accuracy. Repeated tuning on a small test set cannot substantiate a 95% claim.
