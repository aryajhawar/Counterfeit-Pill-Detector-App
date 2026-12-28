# Packaging data

| Local path relative to this folder | Purpose |
|---|---|
| `raw/incoming/` | Unreviewed uploads, including the second copy of the COCO export |
| `raw/roboflow/counterfeit_med_detection_v1/` | Canonical Roboflow train, valid and test folders |
| `processed/roboflow/` | Reproducible image index and bounding-box audit |
| `raw/medicine.zip` | Archive with `dataset/{train,val,test}/{Real,Fake}/` folders for the source-label experiment |
| `raw/images/mobile_captured_drug_packs/` | Individual packaging photographs for manifest and OCR commands |
| `processed/` | Derived images, manifests and local benchmark inputs |

The incoming COCO export duplicates the canonical dataset. Use only one copy. Review the [COCO audit](../docs/datasets.md) before treating any bounding box as a training label. See [commands](../README.md) for preparation and training.
