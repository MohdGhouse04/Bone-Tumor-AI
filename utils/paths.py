"""
=========================================================
Project : BoneTumorAI
File    : paths.py
Purpose : Centralized project path management
Author  : Mahesh Kumar
=========================================================
"""

from pathlib import Path


# =========================================================
# Project Root
# =========================================================

# utils/paths.py -> BoneTumorAI/
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =========================================================
# Configuration
# =========================================================

CONFIG_DIR = PROJECT_ROOT / "configs"


# =========================================================
# Dataset Root
# =========================================================

DATASET_DIR = PROJECT_ROOT / "datasets"


# =========================================================
# BTXRD Dataset
# =========================================================

BTXRD_DIR = DATASET_DIR / "btxrd"

BTXRD_RAW = BTXRD_DIR / "raw"

BTXRD_IMAGES = BTXRD_RAW / "images"

BTXRD_ANNOTATIONS = BTXRD_RAW / "annotations"

BTXRD_METADATA = BTXRD_RAW / "metadata.csv"

BTXRD_MASKS = BTXRD_DIR / "masks"

BTXRD_PROCESSED = BTXRD_DIR / "processed"

BTXRD_SPLITS = BTXRD_DIR / "splits"

BTXRD_ANALYSIS = BTXRD_DIR / "analysis"


# =========================================================
# MRI Dataset
# =========================================================

MRI_DIR = DATASET_DIR / "mri"

MRI_RAW = MRI_DIR / "raw"

MRI_IMAGES = MRI_RAW / "images"

MRI_ANNOTATIONS = MRI_RAW / "annotations"

MRI_MASKS = MRI_DIR / "masks"

MRI_PROCESSED = MRI_DIR / "processed"

MRI_SPLITS = MRI_DIR / "splits"

MRI_ANALYSIS = MRI_DIR / "analysis"


# =========================================================
# Models
# =========================================================

MODELS_DIR = PROJECT_ROOT / "models"

SEGMENTATION_MODELS = MODELS_DIR / "segmentation"

CLASSIFICATION_MODELS = MODELS_DIR / "classification"

ENSEMBLE_MODELS = MODELS_DIR / "ensemble"


# =========================================================
# Training
# =========================================================

TRAINING_DIR = PROJECT_ROOT / "training"


# =========================================================
# Evaluation
# =========================================================

EVALUATION_DIR = PROJECT_ROOT / "evaluation"


# =========================================================
# Diagnostics
# =========================================================

DIAGNOSTICS_DIR = PROJECT_ROOT / "diagnostics"


# =========================================================
# Experiments
# =========================================================

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"


# =========================================================
# Reports
# =========================================================

REPORTS_DIR = PROJECT_ROOT / "reports"


# =========================================================
# Documentation
# =========================================================

DOCS_DIR = PROJECT_ROOT / "docs"


# =========================================================
# Utility Function
# =========================================================

def create_project_directories():
    """
    Creates all required project directories
    if they do not already exist.
    """

    directories = [

        CONFIG_DIR,

        DATASET_DIR,

        BTXRD_DIR,
        BTXRD_RAW,
        BTXRD_IMAGES,
        BTXRD_ANNOTATIONS,
        BTXRD_MASKS,
        BTXRD_PROCESSED,
        BTXRD_SPLITS,
        BTXRD_ANALYSIS,

        MRI_DIR,
        MRI_RAW,
        MRI_IMAGES,
        MRI_ANNOTATIONS,
        MRI_MASKS,
        MRI_PROCESSED,
        MRI_SPLITS,
        MRI_ANALYSIS,

        MODELS_DIR,
        SEGMENTATION_MODELS,
        CLASSIFICATION_MODELS,
        ENSEMBLE_MODELS,

        TRAINING_DIR,

        EVALUATION_DIR,

        DIAGNOSTICS_DIR,

        EXPERIMENTS_DIR,

        REPORTS_DIR,

        DOCS_DIR
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


# =========================================================
# Debug
# =========================================================

if __name__ == "__main__":

    create_project_directories()

    print("=" * 60)
    print("BoneTumorAI Project Paths")
    print("=" * 60)

    print(f"Project Root : {PROJECT_ROOT}")
    print(f"Dataset Root : {DATASET_DIR}")
    print(f"BTXRD Images : {BTXRD_IMAGES}")
    print(f"BTXRD Masks  : {BTXRD_MASKS}")
    print(f"MRI Dataset  : {MRI_DIR}")
    print(f"Models       : {MODELS_DIR}")
    print(f"Experiments  : {EXPERIMENTS_DIR}")