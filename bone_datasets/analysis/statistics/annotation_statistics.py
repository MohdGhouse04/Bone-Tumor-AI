"""
=========================================================
Project : BoneTumorAI
File    : annotation_statistics.py
Purpose : Compute annotation level statistics
Author  : Mahesh Kumar
=========================================================
"""

from collections import Counter

from bone_datasets.core.metadata import DatasetMetadata


class AnnotationStatistics:
    """
    Computes annotation related statistics.
    """

    def __init__(self, dataset: DatasetMetadata):

        self.dataset = dataset

        self.label_counter = Counter()

        self.shape_counter = Counter()

        self.images_with_multiple_objects = 0

        self.images_with_single_object = 0

        self.images_without_objects = 0

        self.invalid_labels = 0

        self.invalid_shapes = 0

        self.compute()

    # =====================================================
    # Compute Statistics
    # =====================================================

    def compute(self):

        for image in self.dataset.images:

            object_count = image.num_objects

            if object_count == 0:

                self.images_without_objects += 1

            elif object_count == 1:

                self.images_with_single_object += 1

            else:

                self.images_with_multiple_objects += 1

            for annotation in image.annotations:

                label = annotation.label

                shape = annotation.shape_type

                # -----------------------------
                # Label Statistics
                # -----------------------------

                if label is None or str(label).strip() == "":

                    self.invalid_labels += 1

                else:

                    self.label_counter[label] += 1

                # -----------------------------
                # Shape Statistics
                # -----------------------------

                if shape is None or str(shape).strip() == "":

                    self.invalid_shapes += 1

                else:

                    self.shape_counter[shape] += 1

    # =====================================================
    # Properties
    # =====================================================

    @property
    def total_labels(self):

        return sum(self.label_counter.values())

    @property
    def total_shapes(self):

        return sum(self.shape_counter.values())

    @property
    def unique_labels(self):

        return len(self.label_counter)

    @property
    def unique_shapes(self):

        return len(self.shape_counter)

    # =====================================================
    # Report
    # =====================================================

    def report(self):

        print("=" * 70)

        print("Annotation Statistics")

        print("=" * 70)

        print()

        print(f"Total Labels               : {self.total_labels}")

        print(f"Unique Labels              : {self.unique_labels}")

        print()

        print(f"Total Shapes               : {self.total_shapes}")

        print(f"Unique Shapes              : {self.unique_shapes}")

        print()

        print(f"Images With Multiple Obj   : {self.images_with_multiple_objects}")

        print(f"Images With Single Obj     : {self.images_with_single_object}")

        print(f"Images Without Objects     : {self.images_without_objects}")

        print()

        print(f"Invalid Labels             : {self.invalid_labels}")

        print(f"Invalid Shapes             : {self.invalid_shapes}")

        print()

        print("=" * 70)

        print("Label Distribution")

        print("=" * 70)

        for label, count in sorted(

            self.label_counter.items(),

            key=lambda x: x[1],

            reverse=True,

        ):

            print(f"{label:<30} {count}")

        print()

        print("=" * 70)

        print("Shape Distribution")

        print("=" * 70)

        for shape, count in sorted(

            self.shape_counter.items(),

            key=lambda x: x[1],

            reverse=True,

        ):

            print(f"{shape:<30} {count}")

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

    statistics = AnnotationStatistics(dataset)

    statistics.report()