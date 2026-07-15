"""
=========================================================
Project : BoneTumorAI
File    : constants.py
Purpose : Common constants used across the dataset pipeline
Author  : Mahesh Kumar
=========================================================
"""

from pathlib import Path

# =========================================================
# Project Information
# =========================================================

PROJECT_NAME = "BoneTumorAI"
PROJECT_VERSION = "1.0.0"

# =========================================================
# Dataset Names
# =========================================================

BTXRD = "btxrd"
MRI = "mri"

SUPPORTED_DATASETS = (
    BTXRD,
    MRI,
)

# =========================================================
# Folder Names
# =========================================================

RAW_FOLDER = "raw"
INTERIM_FOLDER = "interim"
PROCESSED_FOLDER = "processed"

EXTRACTED_FOLDER = "extracted"

IMAGES_FOLDER = "images"
ANNOTATIONS_FOLDER = "annotations"
MASKS_FOLDER = "masks"

SPLITS_FOLDER = "splits"
ANALYSIS_FOLDER = "analysis"

# =========================================================
# File Extensions
# =========================================================

SUPPORTED_IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
)

SUPPORTED_ANNOTATION_EXTENSIONS = (
    ".xml",
    ".json",
)

SUPPORTED_ARCHIVE_EXTENSIONS = (
    ".zip",
)

SUPPORTED_MASK_EXTENSION = ".png"

# =========================================================
# Metadata Files
# =========================================================

METADATA_FILE = "metadata.csv"

IMAGE_MASK_MAPPING_FILE = "image_mask_mapping.csv"

TRAIN_CSV = "train.csv"
VALIDATION_CSV = "validation.csv"
TEST_CSV = "test.csv"

DATASET_STATISTICS_FILE = "dataset_statistics.json"

# =========================================================
# Dataset Split
# =========================================================

DEFAULT_TRAIN_SPLIT = 0.70
DEFAULT_VALIDATION_SPLIT = 0.15
DEFAULT_TEST_SPLIT = 0.15

# =========================================================
# Image Processing
# =========================================================

DEFAULT_IMAGE_SIZE = (512, 512)

DEFAULT_MASK_VALUE = 255
BACKGROUND_VALUE = 0

# =========================================================
# Random Seed
# =========================================================

DEFAULT_RANDOM_SEED = 42

# =========================================================
# Validation
# =========================================================

MIN_IMAGES_REQUIRED = 1
MIN_ANNOTATIONS_REQUIRED = 1

# =========================================================
# Logging
# =========================================================

LOG_SEPARATOR = "=" * 70

# =========================================================
# Common Messages
# =========================================================

EXTRACTION_SUCCESS = "Dataset extracted successfully."

EXTRACTION_FAILED = "Dataset extraction failed."

VERIFICATION_SUCCESS = "Dataset verification successful."

VERIFICATION_FAILED = "Dataset verification failed."

MASK_GENERATION_SUCCESS = "Mask generation completed."

SPLIT_GENERATION_SUCCESS = "Dataset split completed."

# =========================================================
# Path Constants
# =========================================================

CURRENT_FILE = Path(__file__).resolve()

CORE_DIRECTORY = CURRENT_FILE.parent

DATASETS_DIRECTORY = CORE_DIRECTORY.parent

PROJECT_ROOT = DATASETS_DIRECTORY.parent

# =========================================================
# Module Test
# =========================================================

if __name__ == "__main__":

    print(LOG_SEPARATOR)

    print("BoneTumorAI Dataset Constants")

    print(LOG_SEPARATOR)

    print(f"Project Name      : {PROJECT_NAME}")
    print(f"Project Version   : {PROJECT_VERSION}")

    print()

    print("Supported Datasets")

    for dataset in SUPPORTED_DATASETS:
        print(f"  • {dataset}")

    print()

    print("Supported Image Extensions")

    for extension in SUPPORTED_IMAGE_EXTENSIONS:
        print(f"  • {extension}")

    print()

    print(f"Project Root      : {PROJECT_ROOT}")
    print(f"Datasets Folder   : {DATASETS_DIRECTORY}")

    print(LOG_SEPARATOR)