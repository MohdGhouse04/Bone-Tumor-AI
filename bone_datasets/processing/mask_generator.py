"""
=========================================================
Project : BoneTumorAI
File    : mask_generator.py
Purpose : Generate binary segmentation masks from BTXRD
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


class MaskGenerator:
    """
    Generates binary segmentation masks from BTXRD
    polygon annotations.

    Workflow
    --------
    BTXRD Dataset
            │
            ▼
    Parse Annotations
            │
            ▼
    Generate Binary Masks
            │
            ▼
    Save Masks
    """

    def __init__(
        self,
        dataset,
        output_directory: Path,
    ):

        self.dataset = dataset

        self.output_directory = Path(output_directory)

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.total_images = 0

        self.generated_masks = 0

        self.failed_images = 0

        self.skipped_images = 0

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
    
    def create_empty_mask(
        self,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Creates an empty binary mask.

        Parameters
        ----------
        width : int
            Image width.

        height : int
            Image height.

        Returns
        -------
        np.ndarray
            Binary mask initialized with zeros.
        """

        return np.zeros(
            (height, width),
            dtype=np.uint8,
        )

    def clip_polygon(
        self,
        points: List[List[float]],
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Clips polygon coordinates to valid image boundaries.
        """

        polygon = np.array(
            points,
            dtype=np.int32,
        )

        polygon[:, 0] = np.clip(
            polygon[:, 0],
            0,
            width - 1,
        )

        polygon[:, 1] = np.clip(
            polygon[:, 1],
            0,
            height - 1,
        )

        return polygon

    def validate_polygon(
        self,
        polygon: np.ndarray,
    ) -> bool:
        """
        Ensures polygon is valid before drawing.
        """

        if polygon is None:
            return False

        if len(polygon) < 3:
            return False

        return True

    def draw_polygon(
        self,
        mask: np.ndarray,
        polygon: np.ndarray,
    ) -> None:
        """
        Draws a filled polygon on the mask.
        """

        cv2.fillPoly(
            mask,
            [polygon.astype(np.int32)],
            255,
        )
        
    def generate_mask(
        self,
        image_metadata,
    ) -> np.ndarray:
        """
        Generates a binary mask for a single image.
        """

        width = image_metadata.image_width
        height = image_metadata.image_height

        mask = self.create_empty_mask(
            width,
            height,
        )

        for annotation in image_metadata.annotations:

            if annotation.shape_type.lower() != "polygon":
                continue

            polygon = self.clip_polygon(
                annotation.points,
                width,
                height,
            )

            if not self.validate_polygon(
                polygon,
            ):
                continue

            self.draw_polygon(
                mask,
                polygon,
            )

        return mask

    def validate_mask(
        self,
        mask: np.ndarray,
    ) -> bool:
        """
        Validates the generated mask.
        """

        if mask is None:
            return False

        if mask.size == 0:
            return False

        return np.count_nonzero(mask) > 0

    def save_mask(
        self,
        mask: np.ndarray,
        image_name: str,
    ) -> None:
        """
        Saves the generated mask.
        """

        mask_name = (
            Path(image_name).stem
            + "_mask.png"
        )

        output_path = (
            self.output_directory
            / mask_name
        )

        cv2.imwrite(
            str(output_path),
            mask,
        )

    def process_image(
        self,
        image_metadata,
    ) -> bool:
        """
        Processes a single image.
        """

        try:

            mask = self.generate_mask(
                image_metadata,
            )

            if not self.validate_mask(
                mask,
            ):
                self.skipped_images += 1
                return False

            self.save_mask(
                mask,
                image_metadata.image_name,
            )

            self.generated_masks += 1

            return True

        except Exception as e:

            print(f"\nFailed : {image_metadata.image_name}")
            print(f"Reason : {e}")

            self.failed_images += 1

            self.failed_samples.append(
                image_metadata.image_name,
            )

            return False
        
    def generate_report(self) -> None:
        """
        Displays the final mask generation report.
        """

        print()
        print("=" * 70)
        print("BoneTumorAI Mask Generation Report")
        print("=" * 70)
        print()

        print(f"Dataset              : {self.dataset_name}")
        print(f"Total Images         : {self.total_images}")
        print(f"Masks Generated      : {self.generated_masks}")
        print(f"Skipped Images       : {self.skipped_images}")
        print(f"Failed Images        : {self.failed_images}")
        print()
        print(f"Output Directory     : {self.output_directory}")

        if self.failed_samples:

            print()
            print("Failed Samples:")

            for sample in self.failed_samples:
                print(f"  - {sample}")

        print()
        print("=" * 70)

    def generate(self) -> None:
        """
        Generates masks for the entire dataset.
        """

        print("=" * 70)
        print("BoneTumorAI Mask Generator")
        print("=" * 70)
        print()

        self.total_images = len(self.images)

        for image_metadata in tqdm(
            self.images,
            desc="Generating Masks",
        ):
            self.process_image(
                image_metadata,
            )
        self.generate_report()
        
if __name__ == "__main__":
    print("Mask Generator Started")
    dataset_root = (
        PROJECT_ROOT
        / "datasets"
        / "raw"
        / "btxrd"
        / "extracted"
        / "BTXRD"
    )

    output_directory = (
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
    

    generator = MaskGenerator(
        dataset,
        output_directory,
    )

    generator.generate()