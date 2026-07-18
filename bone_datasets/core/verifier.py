"""
=========================================================
Project : BoneTumorAI
File    : verifier.py
Purpose : Verify BTXRD Dataset Integrity
Author  : Mahesh Kumar
=========================================================
"""

from pathlib import Path

from utils.paths import PROJECT_ROOT

from bone_datasets.core.constants import (
    SUPPORTED_IMAGE_EXTENSIONS,
)

from bone_datasets.core.exceptions import (
    DirectoryNotFoundError,
)


class DatasetVerifier:

    def __init__(self):

        self.dataset_root = (
            PROJECT_ROOT
            / "datasets"
            / "raw"
            / "btxrd"
            / "extracted"
            / "BTXRD"
        )

        self.images_directory = self.dataset_root / "images"
        self.annotations_directory = self.dataset_root / "Annotations"

    # =====================================================
    # Verify Folder Structure
    # =====================================================

    def verify_directories(self):

        if not self.dataset_root.exists():

            raise DirectoryNotFoundError(
                f"Dataset Root Missing\n{self.dataset_root}"
            )

        if not self.images_directory.exists():

            raise DirectoryNotFoundError(
                f"Images Folder Missing\n{self.images_directory}"
            )

        if not self.annotations_directory.exists():

            raise DirectoryNotFoundError(
                f"Annotations Folder Missing\n{self.annotations_directory}"
            )

    # =====================================================
    # Read Images
    # =====================================================

    def get_images(self):

        images = []

        for extension in SUPPORTED_IMAGE_EXTENSIONS:

            images.extend(
                self.images_directory.glob(f"*{extension}")
            )

        return sorted(images)

    # =====================================================
    # Read Annotation Files
    # =====================================================

    def get_annotations(self):

        return sorted(
            self.annotations_directory.glob("*.json")
        )

    # =====================================================
    # Dataset Statistics
    # =====================================================

    def generate_statistics(self):

        images = self.get_images()
        annotations = self.get_annotations()

        image_names = {
            image.stem
            for image in images
        }

        annotation_names = {
            annotation.stem
            for annotation in annotations
        }

        annotated_images = image_names.intersection(
            annotation_names
        )

        normal_images = image_names - annotation_names

        invalid_annotations = annotation_names - image_names

        return {

            "dataset_root": self.dataset_root,

            "images_directory": self.images_directory,

            "annotations_directory": self.annotations_directory,

            "total_images": len(image_names),

            "annotated_images": len(annotated_images),

            "normal_images": len(normal_images),

            "total_annotations": len(annotation_names),

            "invalid_annotations": len(invalid_annotations),

            "dataset_valid": len(invalid_annotations) == 0,

        }

    # =====================================================
    # Main Verification
    # =====================================================

    def verify(self):

        self.verify_directories()

        return self.generate_statistics()


# =========================================================
# Testing
# =========================================================

if __name__ == "__main__":

    print("=" * 70)
    print("BoneTumorAI Dataset Verification")
    print("=" * 70)

    verifier = DatasetVerifier()

    report = verifier.verify()

    print()

    print(f"Dataset Root          : {report['dataset_root']}")

    print(f"Images Directory      : {report['images_directory']}")

    print(f"Annotations Directory : {report['annotations_directory']}")

    print()

    print("=" * 70)

    print(f"Total Images          : {report['total_images']}")

    print(f"Annotated Images      : {report['annotated_images']}")

    print(f"Normal Images         : {report['normal_images']}")

    print(f"Annotation Files      : {report['total_annotations']}")

    print(f"Invalid Annotations   : {report['invalid_annotations']}")

    print()

    print(f"Dataset Valid         : {report['dataset_valid']}")

    print("=" * 70)