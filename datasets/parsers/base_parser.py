"""
=========================================================
Project : BoneTumorAI
File    : base_parser.py
Purpose : Abstract Base Parser for all datasets
Author  : Mahesh Kumar
=========================================================
"""

from abc import ABC, abstractmethod


class BaseParser(ABC):
    """
    Base class for all dataset parsers.

    Every dataset parser (BTXRD, MRI, etc.) must inherit from
    this class and implement all abstract methods.
    """

    def __init__(self, dataset_root):

        self.dataset_root = dataset_root

        self.images_directory = None

        self.annotations_directory = None

        self.metadata = []

    # =====================================================
    # Locate Dataset Directories
    # =====================================================

    @abstractmethod
    def locate_directories(self):
        """
        Locate image and annotation directories.
        """
        pass

    # =====================================================
    # Load Annotation Files
    # =====================================================

    @abstractmethod
    def load_annotations(self):
        """
        Load all annotation files.
        """
        pass

    # =====================================================
    # Parse Single Annotation
    # =====================================================

    @abstractmethod
    def parse_annotation(self, annotation_path):
        """
        Parse one annotation file.

        Parameters
        ----------
        annotation_path : Path

        Returns
        -------
        dict
        """
        pass

    # =====================================================
    # Build Metadata
    # =====================================================

    @abstractmethod
    def build_metadata(self):
        """
        Build metadata for the dataset.
        """
        pass

    # =====================================================
    # Validate Metadata
    # =====================================================

    @abstractmethod
    def validate(self):
        """
        Validate parsed metadata.
        """
        pass

    # =====================================================
    # Complete Parsing Pipeline
    # =====================================================

    @abstractmethod
    def parse(self):
        """
        Execute the complete parsing pipeline.

        Returns
        -------
        list
            Parsed dataset metadata.
        """
        pass


# =========================================================
# Testing
# =========================================================

if __name__ == "__main__":

    print("=" * 70)
    print("BoneTumorAI Base Parser")
    print("=" * 70)

    print()

    print("This is an abstract class.")

    print("It cannot be instantiated directly.")

    print()

    print("Derived classes:")

    print("  • BTXRDParser")

    print("  • MRIParser")

    print()

    print("Required methods:")

    print("  ✓ locate_directories()")

    print("  ✓ load_annotations()")

    print("  ✓ parse_annotation()")

    print("  ✓ build_metadata()")

    print("  ✓ validate()")

    print("  ✓ parse()")

    print()

    print("=" * 70)v