"""
=========================================================
Project : BoneTumorAI
File    : splitter.py
Purpose : Split dataset into Train / Validation / Test
Author  : Mahesh Kumar
=========================================================
"""

import random
import shutil
from pathlib import Path
from typing import List

from tqdm import tqdm

from utils.paths import PROJECT_ROOT
from bone_datasets.parsers.btxrd_parser import BTXRDParser


class DatasetSplitter:

    def __init__(
        self,
        dataset,
        image_directory: Path,
        mask_directory: Path,
        output_directory: Path,
        train_ratio: float = 0.70,
        validation_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ):

        self.dataset = dataset

        self.image_directory = Path(image_directory)

        self.mask_directory = Path(mask_directory)

        self.output_directory = Path(output_directory)

        self.train_ratio = train_ratio

        self.validation_ratio = validation_ratio

        self.test_ratio = test_ratio

        self.random_seed = random_seed

        self.total_images = 0

        self.train_count = 0

        self.validation_count = 0

        self.test_count = 0

        random.seed(self.random_seed)

    @property
    def images(self):

        return self.dataset.images

    def create_directories(self):

        for split in [
            "train",
            "val",
            "test",
        ]:

            (
                self.output_directory
                / split
                / "images"
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

            (
                self.output_directory
                / split
                / "masks"
            ).mkdir(
                parents=True,
                exist_ok=True,
            )

    def get_mask_name(
        self,
        image_name: str,
    ):

        return (
            Path(image_name).stem
            + "_mask.png"
        )

    def copy_sample(
        self,
        image_name: str,
        split: str,
    ):

        image_source = (
            self.image_directory
            / image_name
        )

        image_destination = (
            self.output_directory
            / split
            / "images"
            / image_name
        )

        shutil.copy2(
            image_source,
            image_destination,
        )

        mask_name = self.get_mask_name(
            image_name,
        )

        mask_source = (
            self.mask_directory
            / mask_name
        )

        mask_destination = (
            self.output_directory
            / split
            / "masks"
            / mask_name
        )

        shutil.copy2(
            mask_source,
            mask_destination,
        )
        
    def split_dataset(self):
        """
        Splits the dataset into Train / Validation / Test.
        """

        self.create_directories()

        image_names = [
            image.image_name
            for image in self.images
        ]

        random.shuffle(image_names)

        self.total_images = len(image_names)

        train_end = int(
            self.total_images * self.train_ratio
        )

        validation_end = train_end + int(
            self.total_images * self.validation_ratio
        )

        train_images = image_names[:train_end]

        validation_images = image_names[
            train_end:validation_end
        ]

        test_images = image_names[
            validation_end:
        ]

        print("=" * 70)
        print("Splitting Training Set")
        print("=" * 70)

        for image_name in tqdm(train_images):
            self.copy_sample(
                image_name,
                "train",
            )

        print("=" * 70)
        print("Splitting Validation Set")
        print("=" * 70)

        for image_name in tqdm(validation_images):
            self.copy_sample(
                image_name,
                "val",
            )

        print("=" * 70)
        print("Splitting Test Set")
        print("=" * 70)

        for image_name in tqdm(test_images):
            self.copy_sample(
                image_name,
                "test",
            )

        self.train_count = len(train_images)

        self.validation_count = len(
            validation_images
        )

        self.test_count = len(test_images)

    def generate_report(self):

        print()
        print("=" * 70)
        print("BoneTumorAI Dataset Split Report")
        print("=" * 70)
        print()

        print(f"Total Images      : {self.total_images}")

        print(f"Training Images   : {self.train_count}")

        print(
            f"Validation Images : {self.validation_count}"
        )

        print(f"Test Images       : {self.test_count}")

        print()
        print(
            f"Output Directory  : {self.output_directory}"
        )

        print()
        print("=" * 70)

    def split(self):
        """
        Entry point for dataset splitting.
        """

        self.split_dataset()

        self.generate_report()
        
if __name__ == "__main__":

    dataset_root = (
        PROJECT_ROOT
        / "datasets"
        / "raw"
        / "btxrd"
        / "extracted"
        / "BTXRD"
    )

    image_directory = (
        dataset_root
        / "images"
    )

    mask_directory = (
        PROJECT_ROOT
        / "datasets"
        / "processed"
        / "btxrd"
        / "masks"
    )

    output_directory = (
        PROJECT_ROOT
        / "datasets"
        / "processed"
        / "btxrd"
    )

    parser = BTXRDParser(
        dataset_root,
    )

    dataset = parser.parse()

    splitter = DatasetSplitter(
        dataset,
        image_directory,
        mask_directory,
        output_directory,
    )

    splitter.split()