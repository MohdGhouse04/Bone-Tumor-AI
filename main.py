"""
=========================================================
Project : BoneTumorAI
File    : main.py
Purpose : Entry point of the BoneTumorAI framework
Author  : Mahesh Kumar
=========================================================
"""

from utils.config import ConfigManager
from utils.device import get_device
from utils.logger import get_logger
from utils.seed import set_seed
from utils.validator import validate
from utils.paths import create_project_directories


def main():

    # =====================================================
    # Initialize Logger
    # =====================================================

    logger = get_logger()

    logger.info("=" * 60)
    logger.info("Starting BoneTumorAI Framework")
    logger.info("=" * 60)

    try:

        # =================================================
        # Create Project Directories
        # =================================================

        logger.info("Creating project directories...")

        create_project_directories()

        logger.info("Project directories ready.")

        # =================================================
        # Load Configurations
        # =================================================

        logger.info("Loading configuration files...")

        config = ConfigManager()

        logger.info("Configuration files loaded successfully.")

        # =================================================
        # Set Random Seed
        # =================================================

        seed = config.training["training"]["random_seed"]

        set_seed(seed)

        logger.info(f"Random seed set to {seed}")

        # =================================================
        # Validate Project
        # =================================================

        logger.info("Validating project structure...")

        if not validate():

            logger.error("Project validation failed.")

            return

        logger.info("Project validation successful.")

        # =================================================
        # Detect Device
        # =================================================

        device = get_device()

        logger.info(f"Using Device : {device}")

        # =================================================
        # Phase 1 Completed
        # =================================================

        logger.info("=" * 60)
        logger.info("Phase 1 Initialization Completed Successfully")
        logger.info("=" * 60)

        logger.info("Ready for Dataset Engineering Pipeline...")

    except Exception as e:

        logger.exception(f"Unexpected Error: {e}")


if __name__ == "__main__":

    main()