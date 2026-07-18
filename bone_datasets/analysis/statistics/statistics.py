"""
=========================================================
Project : BoneTumorAI
File    : statistics.py
Purpose : Dataset Statistics Orchestrator
Author  : Mahesh Kumar
=========================================================
"""

from utils.paths import PROJECT_ROOT

from bone_datasets.parsers.btxrd_parser import BTXRDParser

from bone_datasets.analysis.statistics.dataset_statistics import (
    DatasetStatistics,
)

from bone_datasets.analysis.statistics.image_statistics import (
    ImageStatistics,
)

from bone_datasets.analysis.statistics.annotation_statistics import (
    AnnotationStatistics,
)

from bone_datasets.analysis.statistics.polygon_statistics import (
    PolygonStatistics,
)


class Statistics:

    """
    Orchestrates all dataset statistics modules.
    """

    def __init__(self, dataset):

        self.dataset = dataset

        self.dataset_statistics = DatasetStatistics(dataset)

        self.image_statistics = ImageStatistics(dataset)

        self.annotation_statistics = AnnotationStatistics(dataset)

        self.polygon_statistics = PolygonStatistics(dataset)

    # =====================================================
    # Display Complete Report
    # =====================================================

    def report(self):

        print()

        print("=" * 80)

        print("BoneTumorAI Dataset Analysis Report")

        print("=" * 80)

        print()

        self.dataset_statistics.report()

        self.image_statistics.report()

        self.annotation_statistics.report()

        self.polygon_statistics.report()

        print()

        print("=" * 80)

        print("Dataset Analysis Completed Successfully")

        print("=" * 80)


# =========================================================
# Testing
# =========================================================

if __name__ == "__main__":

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

    statistics = Statistics(dataset)

    statistics.report()