from pathlib import Path
import pandas as pd

# Define the dataset location
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "ePillID_data"

# Check that the dataset directory exists
if not DATA_DIR.exists():
    raise FileNotFoundError(f"Missing directory: {DATA_DIR}")

# Find all image files
image_extensions = {".jpg", ".jpeg", ".png"}

images = [
    path for path in DATA_DIR.rglob("*")
    if path.is_file()
    and path.suffix.lower() in image_extensions
]

print("=== DATASET OVERVIEW ===")
print("Total images:", len(images))

# Find all CSV files
csv_files = list(DATA_DIR.rglob("*.csv"))

print("\n=== CSV FILES ===")

for file in csv_files:
    print(file.relative_to(DATA_DIR))

# Find the main labels file
label_files = list(DATA_DIR.rglob("all_labels.csv"))

if label_files:
    df = pd.read_csv(label_files[0])

    print("\n=== DATASET DIMENSIONS ===")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n=== COLUMN NAMES ===")
    print(df.columns.tolist())

    print("\n=== FIRST FIVE ROWS ===")
    print(df.head().to_string())

    print("\n=== MISSING VALUES ===")
    print(df.isnull().sum())

else:
    print("\nMain labels file not found.")