"""
=========================================================
Project : BoneTumorAI
File    : image_statistics.py
Purpose : Compute image level statistics
Author  : Mahesh Kumar
=========================================================
"""

from bone_datasets.core.metadata import DatasetMetadata


class ImageStatistics:
    """
    Computes image related statistics.

    Responsibilities
    ----------------
    • Image Width Statistics
    • Image Height Statistics
    • Aspect Ratio Statistics
    • Resolution Statistics
    """

    def __init__(self, dataset: DatasetMetadata):

        self.dataset = dataset

        self.widths = [
            image.image_width
            for image in dataset.images
        ]

        self.heights = [
            image.image_height
            for image in dataset.images
        ]

    # =====================================================
    # Width Statistics
    # =====================================================

    @property
    def average_width(self):

        if not self.widths:
            return 0

        return round(sum(self.widths) / len(self.widths), 2)

    @property
    def minimum_width(self):

        if not self.widths:
            return 0

        return min(self.widths)

    @property
    def maximum_width(self):

        if not self.widths:
            return 0

        return max(self.widths)

    # =====================================================
    # Height Statistics
    # =====================================================

    @property
    def average_height(self):

        if not self.heights:
            return 0

        return round(sum(self.heights) / len(self.heights), 2)

    @property
    def minimum_height(self):

        if not self.heights:
            return 0

        return min(self.heights)

    @property
    def maximum_height(self):

        if not self.heights:
            return 0

        return max(self.heights)

    # =====================================================
    # Aspect Ratio Statistics
    # =====================================================

    @property
    def average_aspect_ratio(self):

        if len(self.dataset.images) == 0:
            return 0

        ratios = []

        for image in self.dataset.images:

            if image.image_height != 0:

                ratios.append(

                    image.image_width /

                    image.image_height

                )

        return round(

            sum(ratios) / len(ratios),

            4

        )

    # =====================================================
    # Resolution Statistics
    # =====================================================

    @property
    def unique_resolutions(self):

        resolutions = set()

        for image in self.dataset.images:

            resolutions.add(

                (

                    image.image_width,

                    image.image_height,

                )

            )

        return sorted(resolutions)

    @property
    def total_unique_resolutions(self):

        return len(self.unique_resolutions)

    # =====================================================
    # Report
    # =====================================================

    def report(self):

        print("=" * 70)

        print("Image Statistics")

        print("=" * 70)

        print()

        print(f"Average Width            : {self.average_width}")

        print(f"Minimum Width            : {self.minimum_width}")

        print(f"Maximum Width            : {self.maximum_width}")

        print()

        print(f"Average Height           : {self.average_height}")

        print(f"Minimum Height           : {self.minimum_height}")

        print(f"Maximum Height           : {self.maximum_height}")

        print()

        print(

            f"Average Aspect Ratio     : "

            f"{self.average_aspect_ratio}"

        )

        print(

            f"Unique Resolutions       : "

            f"{self.total_unique_resolutions}"

        )

        print()

        print("Resolution List")

        print("-" * 70)

        for resolution in self.unique_resolutions:

            print(

                f"{resolution[0]} x {resolution[1]}"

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

    statistics = ImageStatistics(dataset)

    statistics.report()