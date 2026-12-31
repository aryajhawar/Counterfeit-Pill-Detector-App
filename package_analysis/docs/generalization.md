# CNN 2 generalization study

This experiment measures retrieval and claim matching against a labeled gallery. A visual match cannot establish medicine authenticity or contents. The labels identify products. A wrong claim pairs a photograph with another product. No confirmed counterfeit examples enter this evaluation.

## Main comparison

| Metric | V1 | V2 |
|---|---:|---:|
| Blister top-1, five references per product | 217/265 (81.89%) | 248/265 (93.58%) |
| Blister binary claim accuracy | 81.89% | 86.42% |
| Blister false accepts / false rejects | 7 / 89 | 0 / 72 |
| Blister top-1 after background replacement | 218/265 | 246/265 |
| Blister predictions unchanged after replacement | 81.13% | 92.83% |
| Mobile top-1 | 66/66 | 66/66 |
| Mobile binary claim accuracy | 100% | 92.42% |
| Mobile false accepts / false rejects | 0 / 0 | 10 / 0 |

**The original five-reference benchmark missed the 95% top-1 target by four correct identifications.** The [blister evaluation](../evaluation/generalization/pharmassist.json) improved by 11.70 percentage points. V2 corrected 33 errors and introduced two. The neural scores alone retrieved 217 products. Geometrically verified keypoints were important to the combined result. With the two most similar queries excluded by perceptual hash, 246/263 were correct (93.54%). Background replacement changed 19 predictions, down from 50. New mobile retrieval was stable under background replacement, while the binary claim check accepted ten wrong claims. See [mobile results](../evaluation/generalization/mobile.json).

Each binary evaluation pairs the correct product with the strongest incorrect product for that model. Wrong claims may change between V1 and V2. These metrics measure the threshold as well as the ranking. With uncertainty enabled, V2 accepted 175 blister matches, rejected 64 and deferred 26. All 265 constructed mismatches were suspicious. That yields 440/530 correct decisions counting deferrals in the denominator. Keep the [original verifier](verification.md) available for comparison. The new score is particularly conservative for matching blisters.

[Paired results](../evaluation/generalization/paired.json) include a descriptive percentile interval for the top-1 improvement from 10,000 bootstrap samples of the 53 product groups, keeping the five queries for each product together. The interval for the five-reference comparison is +7.17 to +16.60 percentage points. It does not address shared physical specimens or the limited range of products.

[Per-product results](../evaluation/generalization/per_product.csv) show that 44 of 53 products had no retrieval errors in the original gallery. Folvite, Melecobalamine and Paracip-650 each contributed three errors. A visual review of the 17 missed queries found mismatches in the visible face, blister wear and framing. For example, two Paracip-650 misses show blue plastic while the five references show foil. Future collection should cover both faces of intact and opened packs on independent specimens.

## Additional reference coverage

**The frozen model exceeded 95% identification with the expanded gallery.** Increasing enrollment from 265 to 1,785 photos yielded [262/265 correct (98.87%)](../evaluation/generalization/expanded.json). On these same queries, the additional references account for a net increase of 14 correct over V2 with the original gallery. Fifty of the 53 products had all five queries correct. [Bifilac, Paracip-650 and Shelcal 500](../evaluation/generalization/expanded_predictions.csv) each had one error.

* Fifteen queries were within eight perceptual hash bits of a reference. One Redotil query had a zero-distance hash match despite different pixels. Excluding all fifteen for sensitivity analysis yielded 247/250 (98.80%). This check cannot establish specimen independence.
* After background replacement, 259/265 (97.74%) were identified correctly. Eight predictions changed. The synthetic backgrounds were applied to queries only.
* At the same threshold as the original enrollment, the binary claim score was 94.15% (499/530). All 265 constructed mismatches were rejected and 31 matching claims were also rejected. With the uncertainty band enabled, 229 matching claims were consistent, 29 suspicious and seven inconclusive. The three-way score was 494/530 (93.21%) counting deferrals in the denominator.

The increased coverage is valuable for recognizing enrolled products. The results do not estimate generalization to new lots or detection of same-product counterfeits. The next data collection should reserve entirely separate boxes, blister sheets and capture sessions for evaluation.

## Protocol

The original [verification study](verification.md) supplies the fixed mobile and Pharmassist queries, original enrollment photos and V1 comparison. The same 265 blister queries have previously been evaluated, so this is a repeat benchmark. All 53 blister products have five queries each.

* **Fitting** uses 401 mobile photos across 16 training products, excluding Realme 6. Both pretrained encoders are frozen. Each trial fits a new linear projection of the 512 ResNet-18 features for 28 epochs with feature dropout, AdamW and batch-hard triplet loss.
* **Selection** uses 52 mobile validation queries from three other products. Each also gets a deterministic simulated challenge with replacement background, occlusion, blur and exposure change. A single threshold for each run maximizes balanced accuracy on both views together against the strongest wrong claims. Runs compete first on worst-case top-1 across the two views, then summed top-1, summed balanced accuracy and the tenth percentile of the correct vs wrong score difference.
* **Testing** uses 66 mobile queries from three more products, then all 265 Pharmassist queries. Mobile enrollment is the same 253 views of all 22 products as V1. The primary blister comparison enrolls exactly the original 265 references. Source-specific photo selection, fitting and threshold changes based on blister predictions are excluded.
* **Expanded enrollment** is a separate test on the same 265 queries. It adds [1,520 previously unused original images](../evaluation/generalization/extra.csv) of the same products to the gallery without changing any model parameters. No published augmentations are used. The larger gallery changes the retrieval problem. It cannot establish performance with five examples per product.
* The UID check rejects overlap between enrollment and query images. The additional pHash check reports performance after excluding queries within eight bits of any reference, alongside the full result. No photos are dropped from the primary metrics. The data lack trustworthy specimen, lot and session identifiers. Separate photographs may show the same blister, including matching tear patterns.

## What changed

1. Remove the outside 12 pixels from the standardized camera photo before any feature extraction. The initial image is EXIF-corrected, resized to at most 1,024 pixels on the long side and JPEG-encoded. The border guarantee applies at that resolution. It does not cover resampling effects before this step.
2. Use frozen [DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2) patch features to estimate a central foreground by comparing center and perimeter similarity. Align the central connected region with a rotated rectangle and preserve aspect ratio. This assumes a single, roughly centered package. The mask can miss fragments or retain background pixels.
3. Encode the aligned object and a half-turn with both the existing ResNet-18 and DINOv2. Rank candidate views using global and pooled patch features. The shortlist takes one view of each of the first 16 products and up to two additional views of each of the first eight.
4. Compare up to 950 RootSIFT keypoints on the original masked surfaces. Filter ambiguous and repeated matches, check geometric agreement and scale, and reward support across the surface. The selected run combines neural similarity (45%) and local artwork (55%). ResNet receives 45% of the neural weight and DINOv2 the rest. OCR remains available in V1. Text and camera metadata do not enter this experimental score.
5. Rank all enrolled products, then assess an individual claim against the fixed threshold. The CLI retains the 0.025 uncertainty band and returns Inconclusive on an unknown claim or nearly flat input. The binary metric uses the threshold without the band. The three-way metric counts unresolved claims in the denominator. A classification score is not a probability.

The [20 trials](../evaluation/generalization/validation.json) selected [run 5](../evaluation/generalization/selected.npz) before the repeat test. It identified 52/52 clean validation products and 50/52 with simulated damage. The threshold is 0.83639.

## Border-only diagnostics

| Ten-pixel border shown to the diagnostic | Mobile | Original blisters | Expanded blisters |
|---|---:|---:|---:|
| Standardized camera image | 71.21% | 58.11% | 69.43% |
| New edge exposed by trimming | 68.18% | 60.57% | 69.43% |
| Aligned foreground image | 55.30% | 50.75% | 52.64% |

The [border probe](../evaluation/generalization/border_probes.json) masks everything except the outer ten pixels at each processing stage. It uses frozen ResNet-18 embeddings, the original matched and hardest incorrect V1 claims, and a separately calibrated cutoff per stage using only mobile validation claims. Keeping the wrong claims fixed allows comparisons between stages. Each query contributes one true and one wrong claim, so chance is 50%. The raw image collection still has edge cues. Trimming alone exposed a different predictive border. The aligned tensor includes neutral padding and can show the object's silhouette. The alignment probe concerns that representation. The local keypoint branch uses the masked interior at native scale.

With the larger gallery, the aligned border probe accepted 230/265 matches and 216/265 mismatches. Additional references give both claims more chances to exceed the fixed cutoff. A weak probe alone cannot establish background independence. The [raw border check on V2-selected wrong claims](../evaluation/generalization/pharmassist.json) also shows that background cues persist in the photographs.

For a separate input check, the evaluation replaces the outer ten pixels of every standardized query and original reference with random pixels, then compares the actual retained pixels byte for byte. Both neural and local branches operate strictly after trimming. This check covers the outer rim. To test broader background reliance we also replace the area outside V1's estimated package mask with a smooth random color field and repeat the full pipeline. The estimated masks may contain surrounding pixels or miss part of a package.

## Reproduction

Use the repository Python environment. Start with the original [V1 data preparation](verification.md#rebuild) including V1 feature files, masks and OCR caches for the original border comparison. Keep the original Pharmassist archive until the extra enrollment command finishes. The original V1 results and weights are tracked. The new code reads those files and writes to a separate evaluation directory. Rebuild in a fresh package_analysis/data/processed/verification/v2 directory whenever changing inputs or feature code.

```bash
curl -fL --retry 2 -o package_analysis/weights/dinov2_vits14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
python -m package_analysis.training.generalization.data
python -m package_analysis.training.generalization.features mobile hard
python -m package_analysis.training.generalization.train
python -m package_analysis.training.generalization.features pharmassist stress_mobile stress_pharmassist extra
python -m package_analysis.training.generalization.evaluate mobile pharmassist expanded
python -m package_analysis.training.generalization.probe
python -m package_analysis.training.generalization.compare
```

The frozen backbone loader verifies the expected SHA-256 before reading the weight tensors. These runs used Apple MPS with half precision on the encoders. CPU and other accelerators may produce small differences. The larger model files, source images and local caches stay outside Git.

To use the experimental ranking locally, supply the claimed product exactly as it appears in the manifest. The original packaging command remains available.

```bash
python -m package_analysis.scripts.verify_interior --gallery pharmassist --claim Acemiz --image blister.jpg
python -m package_analysis.scripts.verify_interior --gallery pharmassist --expanded --claim Acemiz --image blister.jpg
python -m package_analysis.scripts.verify_interior --gallery mobile --claim carbamide --image package.jpg
```

The public images come from Esraa Abdelmaksoud, Ahmed Gadallah and Ahmed Asad, [Mobile-Captured Drug Packs v3](https://data.mendeley.com/datasets/bsmy5jjysy/3), and Kapilesh N, Tharaka P, Eesha C, Rekha D and Bhargavi R, [Pharmassist v1](https://data.mendeley.com/datasets/zbnhmbbymd/1), both [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This study selects, normalizes, masks and aligns images and derives feature vectors. See the [DINOv2 model card](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md) for the additional frozen encoder.
