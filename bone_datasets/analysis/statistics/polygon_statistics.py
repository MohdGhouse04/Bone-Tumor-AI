"""
=========================================================
Project : BoneTumorAI
File    : polygon_statistics.py
Purpose : Compute polygon and rectangle statistics
Author  : Mahesh Kumar
=========================================================
"""

from bone_datasets.core.metadata import DatasetMetadata


class PolygonStatistics:
    """
    Computes geometry related statistics.

    Responsibilities
    ----------------
    • Polygon Count
    • Rectangle Count
    • Average Polygon Points
    • Maximum Polygon Points
    • Minimum Polygon Points
    """

    def __init__(self, dataset: DatasetMetadata):

        self.dataset = dataset

        self.total_polygons = 0

        self.total_rectangles = 0

        self.total_other_shapes = 0

        self.polygon_points = []

        self.compute()

    # =====================================================
    # Compute Statistics
    # =====================================================

    def compute(self):

        for image in self.dataset.images:

            for annotation in image.annotations:

                shape = annotation.shape_type.lower()

                if shape == "polygon":

                    self.total_polygons += 1

                    self.polygon_points.append(

                        len(annotation.points)

                    )

                elif shape == "rectangle":

                    self.total_rectangles += 1

                else:

                    self.total_other_shapes += 1

    # =====================================================
    # Polygon Statistics
    # =====================================================

    @property
    def average_polygon_points(self):

        if len(self.polygon_points) == 0:

            return 0

        return round(

            sum(self.polygon_points)

            / len(self.polygon_points),

            2,

        )

    @property
    def maximum_polygon_points(self):

        if len(self.polygon_points) == 0:

            return 0

        return max(self.polygon_points)

    @property
    def minimum_polygon_points(self):

        if len(self.polygon_points) == 0:

            return 0

        return min(self.polygon_points)

    # =====================================================
    # Report
    # =====================================================

    def report(self):

        print("=" * 70)

        print("Polygon Statistics")

        print("=" * 70)

        print()

        print(f"Polygon Objects           : {self.total_polygons}")

        print(f"Rectangle Objects         : {self.total_rectangles}")

        print(f"Other Shapes             : {self.total_other_shapes}")

        print()

        print(

            f"Average Polygon Points    : "

            f"{self.average_polygon_points}"

        )

        print(

            f"Maximum Polygon Points    : "

            f"{self.maximum_polygon_points}"

        )

        print(

            f"Minimum Polygon Points    : "

            f"{self.minimum_polygon_points}"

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

    statistics = PolygonStatistics(dataset)

    statistics.report()