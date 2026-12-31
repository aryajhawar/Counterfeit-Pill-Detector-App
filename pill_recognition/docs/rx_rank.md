# Dual-view RxImage identification experiment

**Keep V12 as the default.** Its [existing workflow](../README.md) is unchanged. The best new head matched V12's top choice on every test query and lost one validation hit. The aim here is identifying a catalog product from two tightly cropped views. There is no inference about composition or authenticity.

| Measure | V12 | Experimental head |
|---|---:|---:|
| Validation top 1 | 213/221 (96.38%) | 212/221 (95.93%) |
| Test top 1 | 206/225 (91.56%) | 206/225 (91.56%) |
| Test top 5 | 223/225 (99.11%) | 223/225 (99.11%) |
| Test mean reciprocal rank within shortlist | 0.9509 | 0.9506 |

Exceeding 95% requires 214 correct test pairs. The true product was in the first five for 17 of the 19 errors. One was outside the 15-candidate shortlist and could never be rescued by reranking. Collecting independent phone photos of the confused products in [the rankings](../evaluation/rx_rank/predictions.csv) would be more informative than additional resizes of the same references.

## Where the new data fits

* **NLM RxImage** supplies 4,392 records. Joining NDC and the image suffix produced 926 exact matches to the 4,902-ID ePillID gallery. The 600-pixel composites often depict the same reference material as ePillID. The importer excludes the caption, searches at multiple scales against the labeled front and back, and accepts distinct locations with normalized correlations of at least 0.76. It retained 742 pairs, rejected 166 for low correlation and 18 for unresolved face overlap. See the [registration audit](../evaluation/rx_rank/matches.csv). Unmatched products would require independent queries for evaluation.
* The alternate images cover the correct product for 472 training, 178 validation and 179 test pairs. Only reference pixels enter the comparison. No NDC text, filenames or explicit coverage flags enter the model. The annotated reference bank is shared by design. Different renderings of one photograph do not establish generalization to new tablets.
* **Medical-pills** has 395 training and 112 validation images with 5,594 bounding boxes, all using a single pill class. Some images are empty backgrounds. It belongs upstream of CNN 1 for pill localization. It provides no product identities, front/back links, packaging classes or verified authenticity labels. The supplied README describes generated examples and per-image licensing. No files were redistributed or assigned invented identity labels.

## Training and evaluation

The existing shared ResNet-18 trunk and V12 retrieval stack stay frozen. The new head combines both sides using the two possible face assignments. It compares multiscale descriptors, alternate reference renderings, locally normalized detail averaged over half-turns, registered imprints, color and keypoints. Training uses one correct and six hard negative products. Validation and test use V12's first 15 candidates without inserting targets. The consumer partitions contain 659, 221 and 225 pairs from 432, 141 and 145 mutually disjoint products. Pairing by product does not establish that both photos show the same physical tablet. These are existing project splits and have been evaluated before.

Each of [20 validation runs](../evaluation/rx_rank/results.json) trains its own ranking head with a distinct seed, one of four widths and one of five weights on the V12 score correction. Selection maximizes top-1 count and then reciprocal rank. Run 1 won with a linear head and 0.005 correction. Its [parameters](../evaluation/rx_rank/selected.json) are included. The 95% test target was missed.

## Rebuild and use

From the repository root, prepare the original ePillID pairs and local V5 through V12 dependencies using the [pill guide](../README.md). Place the supplied RxImage tree with table.csv and image/ under pill_recognition/data/raw/rximage/. Use a fresh pill_recognition/data/processed/rx_rank/ cache if changing datasets, paths or upstream weights. The model binds to the local bank and V12 hashes. Regenerate the head if rebuilding those inputs changes the hashes.

```bash
python -m pill_recognition.training.rx_rank
python -m pill_recognition.training.rx_gallery
python -m pill_recognition.training.rx_features
python -m pill_recognition.training.train_rx_rank
python -m pill_recognition.scripts.identify_rx --front front.jpg --back back.jpg
```

Supply distinct, focused, tightly cropped faces of one pill. The command returns the V12 choice and the experimental top five. A closed gallery always has a nearest neighbor even for an unknown tablet.
