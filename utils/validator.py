"""
=========================================================
Project : BoneTumorAI
File    : validator.py
Purpose : Validate project structure
Author  : Mahesh Kumar
=========================================================
"""

from utils.paths import (
    CONFIG_DIR,
    DATASET_DIR,
    MODELS_DIR,
    TRAINING_DIR,
    EVALUATION_DIR,
    EXPERIMENTS_DIR,
    REPORTS_DIR,
    DOCS_DIR,
)


def validate():
    """
    Validate the required project directories.

    Returns
    -------
    bool
        True if all required directories exist,
        otherwise False.
    """

    success = True

    directories = [
        CONFIG_DIR,
        DATASET_DIR,
        MODELS_DIR,
        TRAINING_DIR,
        EVALUATION_DIR,
        EXPERIMENTS_DIR,
        REPORTS_DIR,
        DOCS_DIR,
    ]

    print("=" * 60)
    print("Project Validation")
    print("=" * 60)

    for directory in directories:

        if directory.exists():

            print(f"PASS  {directory}")

        else:

            print(f"FAIL  {directory}")

            success = False

    print("=" * 60)

    if success:
        print("Project validation successful.")
    else:
        print("Project validation failed.")

    return success


if __name__ == "__main__":

    validate()