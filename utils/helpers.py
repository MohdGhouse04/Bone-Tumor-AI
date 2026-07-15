"""
=========================================================
Project : BoneTumorAI
File    : helpers.py
Purpose : Common helper functions
=========================================================
"""

import json
from pathlib import Path


def create_directory(path):

    """
    Creates directory if it doesn't exist.
    """

    Path(path).mkdir(
        parents=True,
        exist_ok=True
    )


def save_json(data, filepath):

    """
    Save dictionary as JSON.
    """

    filepath = Path(filepath)

    filepath.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(filepath, "w") as f:

        json.dump(
            data,
            f,
            indent=4
        )


def load_json(filepath):

    """
    Load JSON file.
    """

    with open(filepath, "r") as f:

        return json.load(f)


def count_parameters(model):

    """
    Count trainable parameters.
    """

    return sum(

        p.numel()

        for p in model.parameters()

        if p.requires_grad

    )


def seconds_to_hms(seconds):

    """
    Convert seconds into HH:MM:SS
    """

    hours = int(seconds // 3600)

    minutes = int((seconds % 3600) // 60)

    seconds = int(seconds % 60)

    return f"{hours:02}:{minutes:02}:{seconds:02}"


if __name__ == "__main__":

    print("=" * 60)

    print("Helper Functions Ready")

    print("=" * 60)

    create_directory("temp")

    print("Directory Created ✔")

    sample = {

        "project": "BoneTumorAI",

        "version": 1.0

    }

    save_json(sample, "temp/sample.json")

    loaded = load_json("temp/sample.json")

    print("Loaded JSON:")

    print(loaded)

    print("3665 seconds →", seconds_to_hms(3665))