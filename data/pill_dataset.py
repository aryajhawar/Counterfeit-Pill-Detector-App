from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_image_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.RandomRotation(
        degrees=20,
        interpolation=transforms.InterpolationMode.BILINEAR
    ),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.1
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class PillDataset(Dataset):

    def __init__(self, csv_path, transform=None):

        self.project_root = Path(__file__).resolve().parents[1]

        self.df = pd.read_csv(
            csv_path,
            dtype={
                "pilltype_id": str,
                "is_front": "boolean",
                "is_ref": "boolean"
            }
        )

        self.transform = transform

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image_path = (
            self.project_root / row["resolved_path"]
        )

        with Image.open(image_path) as source:
            image = source.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "pilltype_id": row["pilltype_id"],
            "is_front": bool(row["is_front"]),
            "is_ref": bool(row["is_ref"])
        }

class PairedPillDataset(Dataset):

    def __init__(self, csv_path, transform=None):

        self.project_root = Path(__file__).resolve().parents[1]

        self.df = pd.read_csv(
            csv_path,
            dtype={"pilltype_id": str}
        )

        self.transform = transform

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        # Locate both images
        front_path = self.project_root / row["front_path"]
        back_path = self.project_root / row["back_path"]

        # Load the front image
        with Image.open(front_path) as source:
            front_image = source.convert("RGB")

        # Load the back image
        with Image.open(back_path) as source:
            back_image = source.convert("RGB")

        # Apply transformations to both images
        if self.transform is not None:

            front_image = self.transform(front_image)
            back_image = self.transform(back_image)

        return {
            "front_image": front_image,
            "back_image": back_image,
            "pilltype_id": row["pilltype_id"]
        }

class ReferenceMatchDataset(Dataset):

    def __init__(
        self,
        consumer_csv,
        reference_csv,
        transform=None,
        reference_transform=None
    ):

        self.consumer_dataset = PillDataset(
            consumer_csv,
            transform
        )

        self.reference_dataset = PillDataset(
            reference_csv,
            reference_transform
            if reference_transform is not None
            else transform
        )

        self.reference_lookup = {}

        for index, row in self.reference_dataset.df.iterrows():

            key = (
                row["pilltype_id"],
                bool(row["is_front"])
            )

            if key in self.reference_lookup:
                raise ValueError(
                    f"Duplicate reference key: {key}"
                )

            self.reference_lookup[key] = index

        # Confirm every consumer image has a matching reference
        for _, row in self.consumer_dataset.df.iterrows():

            key = (
                row["pilltype_id"],
                bool(row["is_front"])
            )

            if key not in self.reference_lookup:
                raise ValueError(
                    f"Missing reference: {key}"
                )

    def __len__(self):

        return len(self.consumer_dataset)

    def __getitem__(self, index):

        consumer = self.consumer_dataset[index]

        key = (
            consumer["pilltype_id"],
            consumer["is_front"]
        )

        reference_index = self.reference_lookup[key]

        reference = self.reference_dataset[reference_index]

        return {
            "consumer_image": consumer["image"],
            "reference_image": reference["image"],
            "pilltype_id": consumer["pilltype_id"]
        }