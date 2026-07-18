"""
=========================================================
Project : BoneTumorAI
File    : metadata.py
Purpose : Common metadata objects used throughout the
          BoneTumorAI framework
Author  : Mahesh Kumar
=========================================================
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# =========================================================
# Annotation Object
# =========================================================

@dataclass
class AnnotationObject:
    """
    Represents a single annotation inside an image.
    """

    label: str

    shape_type: str

    points: List


# =========================================================
# Image Metadata
# =========================================================

@dataclass
class ImageMetadata:
    """
    Represents one image and all its annotations.
    """

    image_id: str

    image_name: str

    image_path: Path

    annotation_path: Path

    image_width: int

    image_height: int

    annotations: List[AnnotationObject] = field(
        default_factory=list
    )

    @property
    def num_objects(self):

        return len(self.annotations)


# =========================================================
# Dataset Metadata
# =========================================================

@dataclass
class DatasetMetadata:
    """
    Represents the complete dataset.
    """

    dataset_name: str

    dataset_root: Path

    images: List[ImageMetadata] = field(
        default_factory=list
    )

    @property
    def total_images(self):

        return len(self.images)

    @property
    def total_annotations(self):

        total = 0

        for image in self.images:

            total += image.num_objects

        return total

    @property
    def image_resolution(self):

        if len(self.images) == 0:

            return None

        first = self.images[0]

        return (

            first.image_width,

            first.image_height,

        )


# =========================================================
# Utility Functions
# =========================================================

def dataset_summary(dataset: DatasetMetadata):

    print("=" * 70)

    print("BoneTumorAI Dataset Metadata")

    print("=" * 70)

    print()

    print(f"Dataset Name        : {dataset.dataset_name}")

    print(f"Dataset Root        : {dataset.dataset_root}")

    print()

    print(f"Total Images        : {dataset.total_images}")

    print(f"Total Objects       : {dataset.total_annotations}")

    print(f"Image Resolution    : {dataset.image_resolution}")

    print()

    print("=" * 70)


# =========================================================
# Testing
# =========================================================

if __name__ == "__main__":

    annotation = AnnotationObject(

        label="other mt",

        shape_type="polygon",

        points=[

            [10, 20],

            [30, 40],

            [50, 60],

        ]

    )

    image = ImageMetadata(

        image_id="IMG000001",

        image_name="IMG000001.jpeg",

        image_path=Path("images/IMG000001.jpeg"),

        annotation_path=Path("Annotations/IMG000001.json"),

        image_width=3213,

        image_height=2397,

        annotations=[annotation]

    )

    dataset = DatasetMetadata(

        dataset_name="BTXRD",

        dataset_root=Path("datasets/raw/btxrd"),

        images=[image]

    )

    dataset_summary(dataset)