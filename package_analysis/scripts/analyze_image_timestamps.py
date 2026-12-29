import re
from pathlib import Path
from datetime import datetime


def main():
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    IMAGE_DIR = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "images"
        / "mobile_captured_drug_packs"
    )

    timestamped = []
    whatsapp = []
    numbered = []
    unrecognized = []

    for path in IMAGE_DIR.glob("*.jpg"):
        name = path.stem

        # Pattern 1: Standard timestamps
        match = re.match(
            r"^(\d{8}_\d{6})(?:_\d+|\(\d+\))?$",
            name
        )

        if match:
            timestamp = datetime.strptime(
                match.group(1), "%Y%m%d_%H%M%S"
            )
            timestamped.append((timestamp, path.name))
            continue

        # Pattern 2: IMG-prefixed timestamps without underscore
        match = re.match(r"^IMG(\d{14})$", name)

        if match:
            timestamp = datetime.strptime(
                match.group(1), "%Y%m%d%H%M%S"
            )
            timestamped.append((timestamp, path.name))
            continue

        # Pattern 3: IMG-prefixed timestamps with underscore
        match = re.match(r"^IMG_(\d{8}_\d{6})$", name)

        if match:
            timestamp = datetime.strptime(
                match.group(1), "%Y%m%d_%H%M%S"
            )
            timestamped.append((timestamp, path.name))
            continue

        # Pattern 4: WhatsApp filenames
        match = re.match(
            r"^IMG-(\d{8})-WA(\d+)(?:-[A-Za-z0-9]+)?$",
            name
        )

        if match:
            date = datetime.strptime(
                match.group(1), "%Y%m%d"
            ).date()

            whatsapp.append({
                "date": date,
                "image_number": match.group(2),
                "filename": path.name
            })
            continue

        # Pattern 5: Numbered camera filenames
        match = re.match(r"^IMG_(\d+)$", name)

        if match:
            numbered.append({
                "image_number": int(match.group(1)),
                "filename": path.name
            })
            continue

        # Pattern 6: Unrecognized filenames
        unrecognized.append(path.name)


    # Sort timestamped images
    timestamped.sort()

    # Print summary
    print("TOTAL DATASET")
    print(
        "Total JPG files:",
        len(timestamped) + len(whatsapp)
        + len(numbered) + len(unrecognized)
    )

    print("\nFILENAME CATEGORIES")
    print("Timestamped images:", len(timestamped))
    print("WhatsApp images:", len(whatsapp))
    print("Numbered camera images:", len(numbered))
    print("Unrecognized images:", len(unrecognized))

    print("\nFIRST 15 TIMESTAMPED IMAGES")
    for timestamp, filename in timestamped[:15]:
        print(timestamp, filename)

    print("\nFIRST 15 NUMBERED CAMERA IMAGES")
    for item in sorted(numbered, key=lambda x: x["image_number"])[:15]:
        print(item["image_number"], item["filename"])

    print("\nFIRST 25 UNRECOGNIZED IMAGES")
    for filename in unrecognized[:25]:
        print(filename)


if __name__ == "__main__":
    main()
