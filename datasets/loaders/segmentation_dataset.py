"""
=========================================================
Project : BoneTumorAI
File    : segmentation_dataset.py
Purpose : PyTorch Dataset for Image Segmentation
Author  : Mahesh Kumar
=========================================================
"""

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from torch.utils.data import Dataset


class SegmentationDataset(Dataset):
    """
    Generic segmentation dataset.

    Expected Directory Structure
    ----------------------------

    dataset/

        images/
            IMG001.jpg
            IMG002.jpg

        masks/
            IMG001_mask.png
            IMG002_mask.png

    Returns
    -------

    {
        "image": Tensor,
        "mask": Tensor,
        "image_path": Path,
        "mask_path": Path
    }
    """

    def __init__(
        self,
        image_directory: Path,
        mask_directory: Path,
        image_size=(512, 512),
        transform=None,
    ):

        self.image_directory = Path(image_directory)

        self.mask_directory = Path(mask_directory)

        self.image_size = image_size

        self.transform = transform

        self.image_paths = self.collect_images()

    def collect_images(
        self,
    ) -> List[Path]:
        """
        Collects all image files.
        """

        valid_extensions = {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tif",
            ".tiff",
        }

        images = []

        for file in sorted(
            self.image_directory.iterdir()
        ):

            if file.suffix.lower() in valid_extensions:

                images.append(file)

        return images

    def __len__(
        self,
    ):

        return len(self.image_paths)

    def get_mask_path(
        self,
        image_path: Path,
    ) -> Path:
        """
        Returns corresponding mask path.
        """

        mask_name = (
            image_path.stem
            + "_mask.png"
        )

        return (
            self.mask_directory
            / mask_name
        )

    def read_image(
        self,
        image_path: Path,
    ) -> np.ndarray:
        """
        Reads RGB image.
        """

        image = cv2.imread(
            str(image_path),
        )

        if image is None:

            raise FileNotFoundError(
                image_path
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB,
        )

        return image

    def read_mask(
        self,
        mask_path: Path,
    ) -> np.ndarray:
        """
        Reads grayscale mask.
        """

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if mask is None:

            raise FileNotFoundError(
                mask_path
            )

        return mask
    
    def resize(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ):
        """
        Resizes image and mask to the configured size.
        """

        image = cv2.resize(
            image,
            self.image_size,
            interpolation=cv2.INTER_LINEAR,
        )

        mask = cv2.resize(
            mask,
            self.image_size,
            interpolation=cv2.INTER_NEAREST,
        )

        return image, mask

    def normalize(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Normalizes image to [0, 1].
        """

        image = image.astype(
            np.float32,
        )

        image /= 255.0

        return image

    def prepare_mask(
        self,
        mask: np.ndarray,
    ) -> np.ndarray:
        """
        Converts mask to binary float mask.
        """

        mask = mask.astype(
            np.float32,
        )

        mask[mask > 0] = 1.0

        return mask

    def to_tensor(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ):
        """
        Converts NumPy arrays to PyTorch tensors.
        """

        image = np.transpose(
            image,
            (2, 0, 1),
        )

        mask = np.expand_dims(
            mask,
            axis=0,
        )

        image = torch.from_numpy(
            image,
        ).float()

        mask = torch.from_numpy(
            mask,
        ).float()

        return image, mask

    def __getitem__(
        self,
        index: int,
    ) -> Dict:

        image_path = self.image_paths[
            index
        ]

        mask_path = self.get_mask_path(
            image_path,
        )

        image = self.read_image(
            image_path,
        )

        mask = self.read_mask(
            mask_path,
        )

        image, mask = self.resize(
            image,
            mask,
        )

        image = self.normalize(
            image,
        )

        mask = self.prepare_mask(
            mask,
        )

        if self.transform is not None:

            transformed = self.transform(
                image=image,
                mask=mask,
            )

            image = transformed["image"]

            mask = transformed["mask"]

        else:

            image, mask = self.to_tensor(
                image,
                mask,
            )

        return {

            "image": image,

            "mask": mask,

            "image_path": str(
                image_path,
            ),

            "mask_path": str(
                mask_path,
            ),

        }
        
if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[2]

    dataset_root = (
        project_root
        / "datasets"
        / "processed"
        / "btxrd"
        / "train"
    )

    dataset = SegmentationDataset(

        image_directory=(
            dataset_root
            / "images"
        ),

        mask_directory=(
            dataset_root
            / "masks"
        ),

    )

    print("=" * 70)
    print("BoneTumorAI Segmentation Dataset")
    print("=" * 70)
    print()

    print(f"Total Samples : {len(dataset)}")

    sample = dataset[0]

    print()

    print("Image Shape :", sample["image"].shape)

    print("Mask Shape  :", sample["mask"].shape)

    print()

    print("Image Path  :", sample["image_path"])

    print("Mask Path   :", sample["mask_path"])

    print()

    print("=" * 70)