# Pill data

| Local path relative to this folder | Purpose |
|---|---|
| `raw/incoming/` | Unreviewed uploads, including the DEA collection and references |
| `raw/ePillID_data/` | Product identification benchmark |
| `raw/authenticity_sources/` | Original published examples for the research pilot |
| `processed/` | Generated image manifests, paired views and train, validation and test splits |
| [annotations/](annotations/) | Imprint annotations, review forms, sources and verified data template |

Paths beginning with `data/` inside the existing pill CSVs are relative to `pill_recognition/`. Keep the CSVs unchanged when moving the repository. Run the [setup commands](../README.md#dataset-setup) from the repository root.

Record independently verified physical samples using the [manifest template](annotations/pill_authenticity_template.csv). Keep private records and images under `raw/`. The DEA collection overlaps with the [published pilot](../docs/published_pills.md), so keep those examples out of training.
