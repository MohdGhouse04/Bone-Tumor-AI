"""
=========================================================
Project : BoneTumorAI
File    : file_manager.py
Purpose : Common file and directory operations
Author  : Mahesh Kumar
=========================================================
"""

from pathlib import Path
import shutil


class FileManager:
    """
    Utility class for handling common file and directory operations.
    """

    @staticmethod
    def create_directory(directory):
        """
        Create a directory if it does not exist.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    @staticmethod
    def delete_directory(directory):
        """
        Delete a directory recursively.
        """
        directory = Path(directory)

        if directory.exists():
            shutil.rmtree(directory)

    @staticmethod
    def copy_file(source, destination):
        """
        Copy a file.
        """
        source = Path(source)
        destination = Path(destination)

        destination.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(source, destination)

    @staticmethod
    def move_file(source, destination):
        """
        Move a file.
        """
        source = Path(source)
        destination = Path(destination)

        destination.parent.mkdir(parents=True, exist_ok=True)

        shutil.move(str(source), str(destination))

    @staticmethod
    def delete_file(file_path):
        """
        Delete a file.
        """
        file_path = Path(file_path)

        if file_path.exists():
            file_path.unlink()

    @staticmethod
    def file_exists(file_path):
        """
        Check whether a file exists.
        """
        return Path(file_path).exists()

    @staticmethod
    def directory_exists(directory):
        """
        Check whether a directory exists.
        """
        return Path(directory).exists()

    @staticmethod
    def list_files(directory, extensions=None):
        """
        List files inside a directory.

        Parameters
        ----------
        directory : str | Path

        extensions : tuple | None
            Example:
            (".png", ".jpg")
        """

        directory = Path(directory)

        if not directory.exists():
            return []

        if extensions is None:
            return sorted(directory.iterdir())

        return sorted([
            file
            for file in directory.iterdir()
            if file.suffix.lower() in extensions
        ])

    @staticmethod
    def count_files(directory, extensions=None):
        """
        Count files inside a directory.
        """

        return len(
            FileManager.list_files(
                directory,
                extensions
            )
        )

    @staticmethod
    def get_file_size(file_path):
        """
        Return file size in MB.
        """

        file_path = Path(file_path)

        if not file_path.exists():
            return 0

        return file_path.stat().st_size / (1024 * 1024)

    @staticmethod
    def clear_directory(directory):
        """
        Remove all contents of a directory.
        """

        directory = Path(directory)

        if not directory.exists():
            return

        for item in directory.iterdir():

            if item.is_file():

                item.unlink()

            elif item.is_dir():

                shutil.rmtree(item)


if __name__ == "__main__":

    print("=" * 70)
    print("BoneTumorAI File Manager")
    print("=" * 70)

    test_dir = Path("temp_test")

    print("\nCreating directory...")
    FileManager.create_directory(test_dir)

    print("Exists:", FileManager.directory_exists(test_dir))

    print("\nNumber of files:", FileManager.count_files(test_dir))

    print("\nClearing directory...")
    FileManager.clear_directory(test_dir)

    print("\nDeleting directory...")
    FileManager.delete_directory(test_dir)

    print("Exists:", FileManager.directory_exists(test_dir))

    print("\nFileManager Ready!")

    print("=" * 70)