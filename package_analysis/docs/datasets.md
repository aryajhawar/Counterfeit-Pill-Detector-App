# Pill and packaging data

## Local Roboflow COCO export

`Counterfeit_med_detection.v1i.coco.zip` is preserved in Downloads. The
extracted files in `package_analysis/data/raw/roboflow/counterfeit_med_detection_v1/` retain
the original train, valid and test folders and annotations. To reproduce
the local index in `package_analysis/data/processed/roboflow/counterfeit_med_detection_v1/`, run

```bash
python -m package_analysis.scripts.index_roboflow --archive ~/Downloads/Counterfeit_med_detection.v1i.coco.zip
```

The archive holds 1,555 images (1,367 train, 123 validation, 65 test).
There are 729 distinct file hashes. All 826 exact repeat copies are within
splits. Similar photos can still depict the same package. The index keeps
one path per hash in `unique_images.csv` and all paths in `images.csv`.
Use `split` and `image_id` together to join to `annotations.csv`.
All 2,822 boxes were within bounds. The class counts are 2,544 authentic
and 278 counterfeit. Twenty images have both labels. A full image cannot
be assigned a single authenticity class from the presence of one box.

Visual review of the distinct images with counterfeit annotations showed
packaging, blister strips and comparison graphics. No reliable two-sided
pill pairing metadata was present. The export is reserved for future work.
No Roboflow images were used in the two-sided pill model.

## Dataset and metadata links extracted from the project overview

The technical plan describes paired ResNet inputs and controlled product
mismatches. The overview lists these ten distinct data links. They are
leads with different annotation types and provenance. Only ePillID was
used for the current pill training experiment.

- [ePillID benchmark](https://github.com/usuyama/ePillID-benchmark)
- [openFDA NDC product metadata](https://open.fda.gov/apis/drug/ndc/)
- [TruMedicines 1K pharmaceutical pill images](https://www.kaggle.com/datasets/trumedicines/1k-pharmaceutical-pill-image-dataset?select=%281%29r15.jpg)
- [Ultralytics Medical Pills](https://docs.ultralytics.com/datasets/detect/medical-pills)
- [Counterfeit Med Detection, Harshini T G R](https://universe.roboflow.com/harshini-t-g-r/counterfeit_med_detection)
- [TruMedicines pharmaceutical tablets](https://www.kaggle.com/datasets/trumedicines/pharmaceutical-tablets-dataset)
- [Counterfeit Drugs 2.0](https://universe.roboflow.com/dacndatn/counterfeit-drugs-2.0-rros5-5nddv/dataset/1/images)
- [Counterfeit Med Detection, version 2](https://universe.roboflow.com/counterfeit-medicine/counterfeit_med_detection-5ugsc-dcvtx/dataset/2)
- [AI-Medisina](https://universe.roboflow.com/counterfeitdrug/final-aimedisina-ghoiq)
- [Blister-Packaged Medicine Thesis](https://universe.roboflow.com/drkehowler-yahoo-com/blister-packaged-medicine-thesis/dataset/3)
