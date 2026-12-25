from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import torch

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

# V4 consumer image augmentation

train_consumer_transform_v4 = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.RandomAffine(
        degrees=180,
        translate=(0.05, 0.05),
        scale=(0.8, 1.0),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),

    transforms.RandomPerspective(
        distortion_scale=0.1,
        p=0.3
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


# V4 reference image augmentation

train_reference_transform_v4 = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.RandomAffine(
        degrees=180,
        translate=(0.05, 0.05),
        scale=(0.8, 1.0),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),

    transforms.RandomPerspective(
        distortion_scale=0.2,
        p=0.5
    ),

    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.15
    ),

    transforms.RandomApply([
        transforms.GaussianBlur(
            kernel_size=3,
            sigma=(0.1, 1.5)
        )
    ], p=0.3),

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

class HardNegativeDataset(ReferenceMatchDataset):

    def __init__(
        self,
        consumer_csv,
        reference_csv,
        hard_negative_csv,
        transform=None,
        reference_transform=None
    ):

        super().__init__(
            consumer_csv,
            reference_csv,
            transform,
            reference_transform
        )

        negative_df = pd.read_csv(
            hard_negative_csv,
            dtype={"pilltype_id": str}
        )

        if negative_df["consumer_path"].duplicated().any():

            raise ValueError(
                "Duplicate consumer paths in hard negatives"
            )

        self.negative_lookup = negative_df.set_index(
            "consumer_path"
        )

        self.reference_path_lookup = {
            row["resolved_path"]: index
            for index, row in
            self.reference_dataset.df.iterrows()
        }

        if set(self.negative_lookup.index) != set(
            self.consumer_dataset.df["resolved_path"]
        ):

            raise ValueError(
                "Hard negative dataset coverage mismatch"
            )

    def __getitem__(self, index):

        sample = super().__getitem__(index)

        consumer_row = self.consumer_dataset.df.iloc[index]

        consumer_path = consumer_row["resolved_path"]

        negative_row = self.negative_lookup.loc[
            consumer_path
        ]

        # Randomly select one of three hard negatives
        negative_number = torch.randint(
            1, 4, (1,)
        ).item()

        negative_path = negative_row[
            f"negative_{negative_number}_path"
        ]

        negative_index = self.reference_path_lookup[
            negative_path
        ]

        negative = self.reference_dataset[negative_index]

        if negative["pilltype_id"] == sample["pilltype_id"]:

            raise ValueError(
                "Hard negative matches the anchor pill type"
            )

        if negative["is_front"] != bool(
            consumer_row["is_front"]
        ):

            raise ValueError(
                "Hard negative side mismatch"
            )

        sample["negative_image"] = negative["image"]

        return sample

class CatalogMatchDataset(Dataset):

    def __init__(
        self,
        consumer_csv,
        reference_csv
    ):

        self.consumer_dataset = PillDataset(
            consumer_csv,
            train_consumer_transform_v4
        )

        self.reference_dataset = PillDataset(
            reference_csv,
            train_reference_transform_v4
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

        # Make sure that the gallery contains
        # reference images only

        if not self.reference_dataset.df["is_ref"].all():
            raise ValueError(
                "Reference dataset contains consumer images"
            )

        # Confirm that every consumer image
        # has a valid reference image

        for _, row in self.consumer_dataset.df.iterrows():

            key = (
                row["pilltype_id"],
                bool(row["is_front"])
            )

            if key not in self.reference_lookup:
                raise ValueError(
                    f"Missing reference: {key}"
                )

        self.num_consumers = len(self.consumer_dataset)

        self.num_references = len(self.reference_dataset)

    def __len__(self):

        return (
            self.num_consumers
            + self.num_references
        )

    def __getitem__(self, index):

        if index < self.num_consumers:

            consumer = self.consumer_dataset[index]

            key = (
                consumer["pilltype_id"],
                consumer["is_front"]
            )

            reference_index = self.reference_lookup[key]

            reference = self.reference_dataset[
                reference_index
            ]

            return {
                "consumer_image": consumer["image"],
                "reference_image": reference["image"],
                "pilltype_id": consumer["pilltype_id"],
                "is_front": consumer["is_front"]
            }

        else:

            reference_index = index - self.num_consumers

            first_view = self.reference_dataset[
                reference_index
            ]

            second_view = self.reference_dataset[
                reference_index
            ]

            return {
                "consumer_image": first_view["image"],
                "reference_image": second_view["image"],
                "pilltype_id": first_view["pilltype_id"],
                "is_front": first_view["is_front"]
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

        front_path = (
            self.project_root / row["front_path"]
        )

        back_path = (
            self.project_root / row["back_path"]
        )


        with Image.open(front_path) as source:

            front_image = source.convert("RGB")


        with Image.open(back_path) as source:

            back_image = source.convert("RGB")


        if self.transform is not None:

            front_image = self.transform(front_image)

            back_image = self.transform(back_image)


        return {
            "front_image": front_image,
            "back_image": back_image,
            "pilltype_id": row["pilltype_id"]
        }