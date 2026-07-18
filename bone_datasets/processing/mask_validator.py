"""
=========================================================
Project : BoneTumorAI
File    : mask_validator.py
Purpose : Validate generated segmentation masks
Author  : Mahesh Kumar
=========================================================
"""

from pathlib import Path
from typing import List

import cv2
import numpy as np

from tqdm import tqdm

from utils.paths import PROJECT_ROOT
from bone_datasets.parsers.btxrd_parser import BTXRDParser


class MaskValidator:
    """
    Validates generated segmentation masks.

    Validation Checks
    -----------------

    ✓ Image Exists

    ✓ Mask Exists

    ✓ Mask Readable

    ✓ Image / Mask Dimensions Match

    ✓ Binary Mask

    ✓ Non-empty Mask
    """

    def __init__(
        self,
        dataset,
        mask_directory: Path,
    ):

        self.dataset = dataset

        self.mask_directory = Path(mask_directory)

        self.total_images = 0

        self.valid_masks = 0

        self.missing_masks = 0

        self.corrupted_masks = 0

        self.dimension_mismatches = 0

        self.empty_masks = 0

        self.invalid_binary_masks = 0

        self.failed_samples: List[str] = []

    @property
    def dataset_name(self):

        return getattr(
            self.dataset,
            "dataset_name",
            "BTXRD",
        )

    @property
    def images(self):

        return self.dataset.images

    def get_mask_path(
        self,
        image_name: str,
    ) -> Path:

        return (
            self.mask_directory
            / (
                Path(image_name).stem
                + "_mask.png"
            )
        )

    def mask_exists(
        self,
        mask_path: Path,
    ) -> bool:

        return mask_path.exists()

    def load_mask(
        self,
        mask_path: Path,
    ):

        return cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

    def is_binary_mask(
        self,
        mask: np.ndarray,
    ) -> bool:

        unique_values = np.unique(mask)

        return set(unique_values).issubset(
            {0, 255}
        )
        
    def validate_dimensions(
        self,
        image_metadata,
        mask: np.ndarray,
    ) -> bool:
        """
        Validates image and mask dimensions.
        """

        expected_height = image_metadata.image_height
        expected_width = image_metadata.image_width

        height, width = mask.shape

        return (
            height == expected_height
            and width == expected_width
        )

    def validate_mask(
        self,
        image_metadata,
        mask_path: Path,
    ) -> bool:
        """
        Validates a single mask.
        """

        if not self.mask_exists(mask_path):

            self.missing_masks += 1

            self.failed_samples.append(
                image_metadata.image_name,
            )

            return False

        mask = self.load_mask(mask_path)

        if mask is None:

            self.corrupted_masks += 1

            self.failed_samples.append(
                image_metadata.image_name,
            )

            return False

        if not self.validate_dimensions(
            image_metadata,
            mask,
        ):

            self.dimension_mismatches += 1

            self.failed_samples.append(
                image_metadata.image_name,
            )

            return False

        if np.count_nonzero(mask) == 0:

            self.empty_masks += 1

            self.failed_samples.append(
                image_metadata.image_name,
            )

            return False

        if not self.is_binary_mask(mask):

            self.invalid_binary_masks += 1

            self.failed_samples.append(
                image_metadata.image_name,
            )

            return False

        self.valid_masks += 1

        return True

    def process_image(
        self,
        image_metadata,
    ) -> bool:
        """
        Validates one image-mask pair.
        """

        try:

            mask_path = self.get_mask_path(
                image_metadata.image_name,
            )

            return self.validate_mask(
                image_metadata,
                mask_path,
            )

        except Exception as e:

            print(
                f"\nValidation Failed : {image_metadata.image_name}"
            )

            print(e)

            self.failed_samples.append(
                image_metadata.image_name,
            )

            return False
        
    def generate_report(self) -> None:
        """
        Displays the validation report.
        """

        dataset_valid = (
            self.missing_masks == 0
            and self.corrupted_masks == 0
            and self.dimension_mismatches == 0
            and self.empty_masks == 0
            and self.invalid_binary_masks == 0
        )

        print()
        print("=" * 70)
        print("BoneTumorAI Mask Validation Report")
        print("=" * 70)
        print()

        print(f"Dataset                 : {self.dataset_name}")
        print(f"Images Checked          : {self.total_images}")
        print(f"Valid Masks             : {self.valid_masks}")
        print()
        print(f"Missing Masks           : {self.missing_masks}")
        print(f"Corrupted Masks         : {self.corrupted_masks}")
        print(f"Dimension Mismatches    : {self.dimension_mismatches}")
        print(f"Empty Masks             : {self.empty_masks}")
        print(f"Invalid Binary Masks    : {self.invalid_binary_masks}")
        print()
        print(f"Dataset Valid           : {dataset_valid}")

        if self.failed_samples:

            print()
            print("Failed Samples:")

            for sample in self.failed_samples:
                print(f"  - {sample}")

        print()
        print("=" * 70)

    def validate(self) -> None:
        """
        Validates all generated masks.
        """

        print("=" * 70)
        print("BoneTumorAI Mask Validator")
        print("=" * 70)
        print()

        self.total_images = len(self.images)

        for image_metadata in tqdm(
            self.images,
            desc="Validating Masks",
        ):
            self.process_image(
                image_metadata,
            )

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

    mask_directory = (
        PROJECT_ROOT
        / "datasets"
        / "processed"
        / "btxrd"
        / "masks"
    )

    parser = BTXRDParser(
        dataset_root,
    )

    dataset = parser.parse()

    validator = MaskValidator(
        dataset,
        mask_directory,
    )

    validator.validate()