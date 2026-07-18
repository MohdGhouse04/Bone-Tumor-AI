"""
=========================================================
Project : BoneTumorAI
File    : dataloader.py
Purpose : Build PyTorch DataLoaders
Author  : Mahesh Kumar
=========================================================
"""

from pathlib import Path
from typing import Tuple

from torch.utils.data import DataLoader

from bone_datasets.loaders.segmentation_dataset import (
    SegmentationDataset,
)


class SegmentationDataLoader:
    """
    Creates PyTorch DataLoaders for
    Train / Validation / Test datasets.
    """

    def __init__(
        self,
        dataset_root: Path,
        image_size=(512, 512),
        batch_size: int = 4,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = False,
        transform=None,
    ):

        self.dataset_root = Path(dataset_root)

        self.image_size = image_size

        self.batch_size = batch_size

        self.shuffle = shuffle

        self.num_workers = num_workers

        self.pin_memory = pin_memory

        self.transform = transform

    def build_dataset(
        self,
        split: str,
    ) -> SegmentationDataset:
        """
        Creates a SegmentationDataset
        for the specified split.
        """

        return SegmentationDataset(

            image_directory=(
                self.dataset_root
                / split
                / "images"
            ),

            mask_directory=(
                self.dataset_root
                / split
                / "masks"
            ),

            image_size=self.image_size,

            transform=self.transform,

        )

    def build_loader(
        self,
        dataset: SegmentationDataset,
        shuffle: bool,
    ) -> DataLoader:
        """
        Builds a PyTorch DataLoader.
        """

        return DataLoader(

            dataset,

            batch_size=self.batch_size,

            shuffle=shuffle,

            num_workers=self.num_workers,

            pin_memory=self.pin_memory,

        )
        
    def create(
        self,
    ) -> Tuple[
        DataLoader,
        DataLoader,
        DataLoader,
    ]:
        """
        Creates Train, Validation and Test
        DataLoaders.
        """

        train_dataset = self.build_dataset(
            "train",
        )

        validation_dataset = self.build_dataset(
            "val",
        )

        test_dataset = self.build_dataset(
            "test",
        )

        train_loader = self.build_loader(
            train_dataset,
            shuffle=self.shuffle,
        )

        validation_loader = self.build_loader(
            validation_dataset,
            shuffle=False,
        )

        test_loader = self.build_loader(
            test_dataset,
            shuffle=False,
        )

        self.generate_report(
            train_dataset,
            validation_dataset,
            test_dataset,
        )

        return (
            train_loader,
            validation_loader,
            test_loader,
        )

    def generate_report(
        self,
        train_dataset: SegmentationDataset,
        validation_dataset: SegmentationDataset,
        test_dataset: SegmentationDataset,
    ) -> None:
        """
        Displays DataLoader summary.
        """

        print()
        print("=" * 70)
        print("BoneTumorAI DataLoader Report")
        print("=" * 70)
        print()

        print(f"Batch Size         : {self.batch_size}")
        print(f"Image Size         : {self.image_size}")
        print(f"Shuffle            : {self.shuffle}")
        print(f"Workers            : {self.num_workers}")
        print(f"Pin Memory         : {self.pin_memory}")

        print()

        print(f"Training Samples   : {len(train_dataset)}")
        print(f"Validation Samples : {len(validation_dataset)}")
        print(f"Test Samples       : {len(test_dataset)}")

        print()

        print(f"Training Batches   : {len(train_dataset) // self.batch_size + (len(train_dataset) % self.batch_size != 0)}")
        print(f"Validation Batches : {len(validation_dataset) // self.batch_size + (len(validation_dataset) % self.batch_size != 0)}")
        print(f"Test Batches       : {len(test_dataset) // self.batch_size + (len(test_dataset) % self.batch_size != 0)}")

        print()
        print("=" * 70)
        
if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    dataset_root = (
        project_root
        / "datasets"
        / "processed"
        / "btxrd"
    )

    loader_builder = SegmentationDataLoader(

        dataset_root=dataset_root,

        batch_size=4,

        image_size=(512, 512),

        shuffle=True,

        num_workers=0,

        pin_memory=False,

    )

    train_loader, validation_loader, test_loader = (
        loader_builder.create()
    )

    batch = next(iter(train_loader))

    print()
    print("=" * 70)
    print("First Training Batch")
    print("=" * 70)
    print()

    print("Images :", batch["image"].shape)
    print("Masks  :", batch["mask"].shape)

    print()
    print("=" * 70)