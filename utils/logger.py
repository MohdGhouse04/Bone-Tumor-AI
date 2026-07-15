"""
=========================================================
Project : BoneTumorAI
File    : logger.py
Purpose : Centralized logging utility
=========================================================
"""

import logging
from pathlib import Path

from utils.paths import EXPERIMENTS_DIR


def get_logger(name: str = "BoneTumorAI") -> logging.Logger:
    """
    Creates and returns a project logger.
    """

    log_dir = EXPERIMENTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "project.log"

    logger = logging.getLogger(name)

    if logger.hasHandlers():
        return logger

    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # File
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


if __name__ == "__main__":

    logger = get_logger()

    logger.info("Logger Initialized Successfully")
    logger.warning("This is a warning.")
    logger.error("This is an error.")