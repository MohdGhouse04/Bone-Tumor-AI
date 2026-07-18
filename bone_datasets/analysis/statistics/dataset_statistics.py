"""
=========================================================
Project : BoneTumorAI
File    : dataset_statistics.py
Purpose : Compute dataset level statistics
Author  : Mahesh Kumar
=========================================================
"""

from bone_datasets.core.metadata import DatasetMetadata


class DatasetStatistics:
    """
    Computes high-level statistics for a dataset.
    """

    def __init__(self, dataset: DatasetMetadata):

        self.dataset = dataset

    # =====================================================
    # Basic Counts
    # =====================================================

    @property
    def dataset_name(self):

        return self.dataset.dataset_name

    @property
    def dataset_root(self):

        return self.dataset.dataset_root

    @property
    def total_images(self):

        return self.dataset.total_images

    @property
    def total_objects(self):

        return self.dataset.total_annotations

    # =====================================================
    # Object Statistics
    # =====================================================

    @property
    def average_objects_per_image(self):

        if self.total_images == 0:

            return 0.0

        return round(

            self.total_objects / self.total_images,

            2

        )

    @property
    def maximum_objects_per_image(self):

        if self.total_images == 0:

            return 0

        return max(

            image.num_objects

            for image in self.dataset.images

        )

    @property
    def minimum_objects_per_image(self):

        if self.total_images == 0:

            return 0

        return min(

            image.num_objects

            for image in self.dataset.images

        )

    @property
    def images_without_objects(self):

        count = 0

        for image in self.dataset.images:

            if image.num_objects == 0:

                count += 1

        return count

    @property
    def annotated_images(self):

        return (

            self.total_images

            - self.images_without_objects

        )

    # =====================================================
    # Report
    # =====================================================

    def report(self):

        print("=" * 70)

        print("Dataset Statistics")

        print("=" * 70)

        print()

        print(f"Dataset Name              : {self.dataset_name}")

        print(f"Dataset Root              : {self.dataset_root}")

        print()

        print(f"Total Images              : {self.total_images}")

        print(f"Annotated Images          : {self.annotated_images}")

        print(f"Images Without Objects    : {self.images_without_objects}")

        print()

        print(f"Total Objects             : {self.total_objects}")

        print(

            f"Average Objects / Image   : "

            f"{self.average_objects_per_image}"

        )

        print(

            f"Maximum Objects / Image   : "

            f"{self.maximum_objects_per_image}"

        )

        print(

            f"Minimum Objects / Image   : "

            f"{self.minimum_objects_per_image}"

        )

        print()

        print("=" * 70)


# =========================================================
# Testing
# =========================================================

if __name__ == "__main__":

    from utils.paths import PROJECT_ROOT

    from bone_datasets.parsers.btxrd_parser import BTXRDParser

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

    statistics = DatasetStatistics(dataset)

    statistics.report()