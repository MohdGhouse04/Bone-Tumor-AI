"""
=========================================================
Project : BoneTumorAI
File    : trainer.py
Purpose : Training Pipeline
Author  : Mahesh Kumar
=========================================================
"""

from pathlib import Path

import torch
from tqdm import tqdm

from metrics.metrics import (
    SegmentationMetrics,
)
class Trainer:
    """
    Generic Trainer for BoneTumorAI.
    """

    def __init__(
        self,
        model,
        train_loader,
        validation_loader,
        criterion,
        optimizer,
        device,
        checkpoint_directory: Path,
    ):

        self.model = model

        self.train_loader = train_loader

        self.validation_loader = validation_loader

        self.criterion = criterion

        self.optimizer = optimizer

        self.device = device

        self.checkpoint_directory = Path(
            checkpoint_directory,
        )

        self.checkpoint_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.best_validation_loss = float(
            "inf",
        )

        self.metric_calculator = SegmentationMetrics()

        self.validation_metrics = {

            "dice": 0.0,

            "iou": 0.0,

            "precision": 0.0,

            "recall": 0.0,

        }   
        self.model.to(
            self.device,
        )

    @property
    def model_name(
        self,
    ):

        return self.model.__class__.__name__

    def move_to_device(
        self,
        batch,
    ):

        images = batch[
            "image"
        ].to(
            self.device,
        )

        masks = batch[
            "mask"
        ].to(
            self.device,
        )

        return images, masks

    def save_checkpoint(
        self,
        epoch: int,
        validation_loss: float,
    ):

        checkpoint_path = (

            self.checkpoint_directory

            / "best_model.pth"

        )

        torch.save(

            {

                "epoch": epoch,

                "model_state_dict":
                    self.model.state_dict(),

                "optimizer_state_dict":
                    self.optimizer.state_dict(),

                "validation_loss":
                    validation_loss,

            },

            checkpoint_path,

        )

        print()

        print(
            f"Best model saved -> {checkpoint_path}"
        )

    def print_epoch_header(
        self,
        epoch: int,
        epochs: int,
    ):

        print()

        print("=" * 70)

        print(
            f"Epoch {epoch}/{epochs}"
        )

        print("=" * 70)

        print()

    def print_epoch_summary(
        self,
        train_loss: float,
        validation_loss: float,
    ):

        print()
        print("-" * 70)

        print(
            f"Training Loss   : {train_loss:.6f}"
        )

        print(
            f"Validation Loss : {validation_loss:.6f}"
        )

        print()

        print(
            f"Dice Score      : {self.validation_metrics['dice']:.6f}"
        )

        print(
            f"IoU             : {self.validation_metrics['iou']:.6f}"
        )

        print(
            f"Precision       : {self.validation_metrics['precision']:.6f}"
        )

        print(
            f"Recall          : {self.validation_metrics['recall']:.6f}"
        )

        print("-" * 70)

        print()
        
    def train_one_epoch(
        self,
    ) -> float:
        """
        Trains the model for one epoch.

        Returns
        -------
        float
            Average training loss.
        """

        self.model.train()

        running_loss = 0.0

        progress_bar = tqdm(

            self.train_loader,

            desc="Training",

            leave=False,

        )

        for batch in progress_bar:

            images, masks = self.move_to_device(
                batch,
            )

            self.optimizer.zero_grad()

            predictions = self.model(
                images,
            )

            loss = self.criterion(
                predictions,
                masks,
            )

            loss.backward()

            self.optimizer.step()

            running_loss += loss.item()

            progress_bar.set_postfix(

                loss=f"{loss.item():.4f}",

            )

        average_loss = (

            running_loss

            / len(self.train_loader)

        )

        return average_loss
    
    def validate(
        self,
    ) -> float:
        """
        Evaluates the model on the validation dataset.

        Returns
        -------
        float
            Average validation loss.
        """

        self.model.eval()

        running_loss = 0.0

        metric_sums = {

            "dice": 0.0,

            "iou": 0.0,

            "precision": 0.0,

            "recall": 0.0,

        }

        progress_bar = tqdm(

            self.validation_loader,

            desc="Validation",

            leave=False,

        )

        with torch.no_grad():

            for batch in progress_bar:

                images, masks = self.move_to_device(
                    batch,
                )

                predictions = self.model(
                    images,
                )

                loss = self.criterion(
                    predictions,
                    masks,
                )

                running_loss += loss.item()

                metrics = self.metric_calculator(

                    predictions,

                    masks,

                )

                for key in metric_sums:

                    metric_sums[key] += metrics[key]

                progress_bar.set_postfix(

                    loss=f"{loss.item():.4f}",

                )

        average_loss = (

            running_loss

            / len(self.validation_loader)

        )

        self.validation_metrics = {

            key: value / len(self.validation_loader)

            for key, value in metric_sums.items()

        }

        return average_loss
    
    def train(
        self,
        epochs: int,
    ) -> None:
        """
        Trains the model for the specified number of epochs.
        """

        print("=" * 70)
        print(f"Training {self.model_name}")
        print("=" * 70)

        for epoch in range(
            1,
            epochs + 1,
        ):

            self.print_epoch_header(
                epoch,
                epochs,
            )

            train_loss = self.train_one_epoch()

            validation_loss = self.validate()

            self.print_epoch_summary(
                train_loss,
                validation_loss,
            )

            if (
                validation_loss
                < self.best_validation_loss
            ):

                self.best_validation_loss = (
                    validation_loss
                )

                self.save_checkpoint(
                    epoch,
                    validation_loss,
                )

        print()
        print("=" * 70)
        print("Training Completed")
        print("=" * 70)
        
# if __name__ == "__main__":

#     print("=" * 70)
#     print("BoneTumorAI Trainer")
#     print("=" * 70)
#     print()

#     print(
#         "Trainer module loaded successfully."
#     )

#     print(
#         "Use train_segmentation.py "
#         "to start model training."
#     )

#     print()

#     print("=" * 70)