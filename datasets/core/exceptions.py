"""
=========================================================
Project : BoneTumorAI
File    : exceptions.py
Purpose : Custom exceptions for the dataset pipeline
Author  : Mahesh Kumar
=========================================================
"""


class DatasetError(Exception):
    """
    Base exception for all dataset-related errors.
    """
    pass


# =========================================================
# Dataset Errors
# =========================================================

class DatasetNotFoundError(DatasetError):
    """
    Raised when the requested dataset is not found.
    """
    pass


class InvalidDatasetError(DatasetError):
    """
    Raised when an unsupported dataset is requested.
    """
    pass


# =========================================================
# Archive Errors
# =========================================================

class ArchiveNotFoundError(DatasetError):
    """
    Raised when the dataset archive (.zip) is missing.
    """
    pass


class ArchiveExtractionError(DatasetError):
    """
    Raised when extraction of the archive fails.
    """
    pass


# =========================================================
# Directory Errors
# =========================================================

class DirectoryNotFoundError(DatasetError):
    """
    Raised when an expected directory does not exist.
    """
    pass


# =========================================================
# File Errors
# =========================================================

class ImageNotFoundError(DatasetError):
    """
    Raised when an image file is missing.
    """
    pass


class AnnotationNotFoundError(DatasetError):
    """
    Raised when an annotation file is missing.
    """
    pass


class MaskNotFoundError(DatasetError):
    """
    Raised when a segmentation mask is missing.
    """
    pass


class MetadataNotFoundError(DatasetError):
    """
    Raised when metadata.csv is missing.
    """
    pass


# =========================================================
# Annotation Errors
# =========================================================

class InvalidAnnotationError(DatasetError):
    """
    Raised when an annotation file is invalid or corrupted.
    """
    pass


class InvalidBoundingBoxError(DatasetError):
    """
    Raised when a bounding box is malformed.
    """
    pass


# =========================================================
# Dataset Preparation Errors
# =========================================================

class MaskGenerationError(DatasetError):
    """
    Raised when mask generation fails.
    """
    pass


class DatasetSplitError(DatasetError):
    """
    Raised when dataset splitting fails.
    """
    pass


class DatasetValidationError(DatasetError):
    """
    Raised when dataset validation fails.
    """
    pass


class DatasetStatisticsError(DatasetError):
    """
    Raised when dataset statistics computation fails.
    """
    pass


# =========================================================
# Testing
# =========================================================

if __name__ == "__main__":

    print("=" * 70)
    print("BoneTumorAI Dataset Exceptions")
    print("=" * 70)

    exception_classes = [
        DatasetError,
        DatasetNotFoundError,
        InvalidDatasetError,
        ArchiveNotFoundError,
        ArchiveExtractionError,
        DirectoryNotFoundError,
        ImageNotFoundError,
        AnnotationNotFoundError,
        MaskNotFoundError,
        MetadataNotFoundError,
        InvalidAnnotationError,
        InvalidBoundingBoxError,
        MaskGenerationError,
        DatasetSplitError,
        DatasetValidationError,
        DatasetStatisticsError,
    ]

    print("Registered Exceptions:\n")

    for exception in exception_classes:
        print(f"✓ {exception.__name__}")

    print("\nTotal Exceptions:", len(exception_classes))

    print("=" * 70)