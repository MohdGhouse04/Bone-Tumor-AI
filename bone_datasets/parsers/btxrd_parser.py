"""
=========================================================
Project : BoneTumorAI
File    : btxrd_parser.py
Purpose : Parser for BTXRD LabelMe Dataset
Author  : Mahesh Kumar
=========================================================
"""

import json
from pathlib import Path

from bone_datasets.parsers.base_parser import BaseParser

from bone_datasets.core.metadata import (
    AnnotationObject,
    ImageMetadata,
    DatasetMetadata,
)

from bone_datasets.core.exceptions import (
    DirectoryNotFoundError,
    InvalidAnnotationError,
)


class BTXRDParser(BaseParser):

    """
    Parser for BTXRD LabelMe Dataset.
    """

    def __init__(self, dataset_root):

        super().__init__(dataset_root)

        self.locate_directories()

    # =====================================================
    # Locate Directories
    # =====================================================

    def locate_directories(self):

        self.images_directory = self.dataset_root / "images"

        self.annotations_directory = (
            self.dataset_root / "Annotations"
        )

        if not self.images_directory.exists():

            raise DirectoryNotFoundError(

                f"Images directory not found\n"

                f"{self.images_directory}"

            )

        if not self.annotations_directory.exists():

            raise DirectoryNotFoundError(

                f"Annotations directory not found\n"

                f"{self.annotations_directory}"

            )

    # =====================================================
    # Load Annotation Files
    # =====================================================

    def load_annotations(self):

        return sorted(

            self.annotations_directory.glob("*.json")

        )

    # =====================================================
    # Parse Single Annotation
    # =====================================================

    def parse_annotation(self, annotation_path):

        try:

            with open(

                annotation_path,

                "r",

                encoding="utf-8"

            ) as file:

                data = json.load(file)

        except Exception as e:

            raise InvalidAnnotationError(

                f"Unable to parse\n"

                f"{annotation_path}\n"

                f"{e}"

            )

        annotation_objects = []

        for shape in data.get("shapes", []):

            annotation = AnnotationObject(

                label=shape.get("label"),

                shape_type=shape.get("shape_type"),

                points=shape.get("points"),

            )

            annotation_objects.append(annotation)

        image = ImageMetadata(

            image_id=Path(

                data["imagePath"]

            ).stem,

            image_name=data["imagePath"],

            image_path=self.images_directory /

            data["imagePath"],

            annotation_path=annotation_path,

            image_width=data["imageWidth"],

            image_height=data["imageHeight"],

            annotations=annotation_objects,

        )

        return image

    # =====================================================
    # Build Metadata
    # =====================================================

    def build_metadata(self):

        dataset = DatasetMetadata(

            dataset_name="BTXRD",

            dataset_root=self.dataset_root,

        )

        annotation_files = self.load_annotations()

        for annotation_file in annotation_files:

            image = self.parse_annotation(

                annotation_file

            )

            dataset.images.append(image)

        return dataset

    # =====================================================
    # Validate Metadata
    # =====================================================

    def validate(self, dataset):

        for image in dataset.images:

            if not image.image_path.exists():

                raise FileNotFoundError(

                    f"Image not found\n"

                    f"{image.image_path}"

                )

        return True

    # =====================================================
    # Parse Entire Dataset
    # =====================================================

    def parse(self):

        dataset = self.build_metadata()

        self.validate(dataset)

        return dataset


# =========================================================
# Testing
# =========================================================

if __name__ == "__main__":

    from utils.paths import PROJECT_ROOT

    dataset_root = (

        PROJECT_ROOT

        / "datasets"

        / "raw"

        / "btxrd"

        / "extracted"

        / "BTXRD"

    )

    parser = BTXRDParser(dataset_root)

    dataset = parser.parse()

    print("=" * 70)

    print("BoneTumorAI BTXRD Parser")

    print("=" * 70)

    print()

    print(

        f"Dataset Name : {dataset.dataset_name}"

    )

    print(

        f"Dataset Root : {dataset.dataset_root}"

    )

    print()

    print(

        f"Total Images : {dataset.total_images}"

    )

    print(

        f"Total Objects : {dataset.total_annotations}"

    )

    print()

    first = dataset.images[0]

    print("=" * 70)

    print("First Image")

    print("=" * 70)

    print(

        f"Image ID : {first.image_id}"

    )

    print(

        f"Image Name : {first.image_name}"

    )

    print(

        f"Resolution : "

        f"{first.image_width} x "

        f"{first.image_height}"

    )

    print(

        f"Objects : "

        f"{first.num_objects}"

    )

    print()

    print("Annotations")

    print()

    for annotation in first.annotations:

        print(

            f"Label : {annotation.label}"

        )

        print(

            f"Shape : {annotation.shape_type}"

        )

        print(

            f"Points : "

            f"{len(annotation.points)}"

        )

        print()

    print("=" * 70)