"""
=========================================================
Project : BoneTumorAI
File    : extractor.py
Purpose : Generic dataset archive extraction utility
Author  : Mahesh Kumar
=========================================================
"""

from pathlib import Path
import zipfile

from bone_datasets.core.file_manager import FileManager

from bone_datasets.core.exceptions import (
    ArchiveNotFoundError,
    ArchiveExtractionError,
)

from bone_datasets.core.constants import (
    SUPPORTED_ARCHIVE_EXTENSIONS,
    EXTRACTED_FOLDER,
)


class DatasetExtractor:
    """
    Generic dataset extractor.

    Supports extracting ZIP archives into an
    'extracted' directory.

    Example
    -------
    raw/
        btxrd/
            BTXRD.zip

    becomes

    raw/
        btxrd/
            BTXRD.zip
            extracted/
    """

    def __init__(self, archive_path):

        self.archive_path = Path(archive_path)

        self.extract_directory = (
            self.archive_path.parent / EXTRACTED_FOLDER
        )

    def validate_archive(self):
        """
        Validate archive existence and extension.
        """

        if not self.archive_path.exists():

            raise ArchiveNotFoundError(
                f"Archive not found:\n{self.archive_path}"
            )

        if self.archive_path.suffix.lower() not in SUPPORTED_ARCHIVE_EXTENSIONS:

            raise ArchiveExtractionError(
                f"Unsupported archive format:\n{self.archive_path.suffix}"
            )

        return True

    def extract(self):
        """
        Extract archive.
        """

        self.validate_archive()

        FileManager.create_directory(
            self.extract_directory
        )

        try:

            with zipfile.ZipFile(
                self.archive_path,
                "r"
            ) as zip_ref:

                zip_ref.extractall(
                    self.extract_directory
                )

        except Exception as e:

            raise ArchiveExtractionError(
                f"Extraction failed:\n{e}"
            )

        return self.extract_directory

    def verify(self):
        """
        Verify extraction.
        """

        if not self.extract_directory.exists():

            raise ArchiveExtractionError(
                "Extraction directory does not exist."
            )

        files = list(
            self.extract_directory.rglob("*")
        )

        if len(files) == 0:

            raise ArchiveExtractionError(
                "Extraction produced an empty directory."
            )

        return True

    def extract_and_verify(self):
        """
        Complete extraction pipeline.
        """

        extracted = self.extract()

        self.verify()

        return extracted


if __name__ == "__main__":

    print("=" * 70)

    print("BoneTumorAI Dataset Extractor")

    print("=" * 70)

    archive = input(
        "\nEnter ZIP file path:\n> "
    )

    extractor = DatasetExtractor(archive)

    try:

        extracted = extractor.extract_and_verify()

        print("\nExtraction Successful")

        print(f"\nExtracted To:\n{extracted}")

    except Exception as e:

        print(f"\nERROR\n{e}")

    print("\n" + "=" * 70)