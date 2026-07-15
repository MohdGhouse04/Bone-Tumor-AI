"""
=========================================================
Project : BoneTumorAI
File    : config.py
Purpose : Load YAML configuration files
=========================================================
"""

from pathlib import Path
import yaml

from utils.paths import CONFIG_DIR


class ConfigManager:
    """
    Loads all project configuration files.
    """

    def __init__(self):

        self.dataset = self.load_yaml(CONFIG_DIR / "dataset_config.yaml")
        self.training = self.load_yaml(CONFIG_DIR / "training_config.yaml")
        self.model = self.load_yaml(CONFIG_DIR / "model_config.yaml")

    @staticmethod
    def load_yaml(path: Path):

        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found:\n{path}")

        with open(path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)


# ---------------------------------------------------------
# Debug
# ---------------------------------------------------------

if __name__ == "__main__":

    config = ConfigManager()

    print("=" * 60)

    print("Dataset Configuration")

    print("=" * 60)

    print(config.dataset)

    print()

    print("=" * 60)

    print("Training Configuration")

    print("=" * 60)

    print(config.training)

    print()

    print("=" * 60)

    print("Model Configuration")

    print("=" * 60)

    print(config.model)