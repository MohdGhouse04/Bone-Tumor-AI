"""
=========================================================
Project : BoneTumorAI
File    : segmentation_metrics.py
Purpose : Segmentation Evaluation Metrics
Author  : Mahesh Kumar
=========================================================
"""

import torch
import torch.nn as nn


class SegmentationMetrics(nn.Module):
    """
    Computes segmentation metrics.

    Metrics
    -------
    - Dice Score
    - IoU (Jaccard)
    - Precision
    - Recall
    """

    def __init__(
        self,
        threshold: float = 0.5,
        smooth: float = 1e-6,
    ):

        super().__init__()

        self.threshold = threshold

        self.smooth = smooth

    def preprocess(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ):
        """
        Converts logits to binary masks.
        """

        prediction = torch.sigmoid(
            prediction,
        )

        prediction = (
            prediction > self.threshold
        ).float()

        prediction = prediction.view(
            prediction.size(0),
            -1,
        )

        target = target.view(
            target.size(0),
            -1,
        )

        return prediction, target
    
    def dice_score(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes Dice Score.
        """

        intersection = (
            prediction * target
        ).sum(dim=1)

        denominator = (
            prediction.sum(dim=1)
            + target.sum(dim=1)
        )

        dice = (

            2.0 * intersection
            + self.smooth

        ) / (

            denominator
            + self.smooth

        )

        return dice.mean()

    def iou(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes Intersection over Union.
        """

        intersection = (
            prediction * target
        ).sum(dim=1)

        union = (

            prediction.sum(dim=1)

            +

            target.sum(dim=1)

            -

            intersection

        )

        iou = (

            intersection
            + self.smooth

        ) / (

            union
            + self.smooth

        )

        return iou.mean()

    def precision(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes Precision.
        """

        true_positive = (
            prediction * target
        ).sum(dim=1)

        false_positive = (
            prediction * (1 - target)
        ).sum(dim=1)

        precision = (

            true_positive
            + self.smooth

        ) / (

            true_positive
            + false_positive
            + self.smooth

        )

        return precision.mean()

    def recall(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes Recall.
        """

        true_positive = (
            prediction * target
        ).sum(dim=1)

        false_negative = (
            (1 - prediction) * target
        ).sum(dim=1)

        recall = (

            true_positive
            + self.smooth

        ) / (

            true_positive
            + false_negative
            + self.smooth

        )

        return recall.mean()
    
    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> dict:
        """
        Computes all segmentation metrics.

        Returns
        -------
        dict
            {
                "dice": float,
                "iou": float,
                "precision": float,
                "recall": float,
            }
        """

        prediction, target = self.preprocess(
            prediction,
            target,
        )

        metrics = {

            "dice": self.dice_score(
                prediction,
                target,
            ).item(),

            "iou": self.iou(
                prediction,
                target,
            ).item(),

            "precision": self.precision(
                prediction,
                target,
            ).item(),

            "recall": self.recall(
                prediction,
                target,
            ).item(),

        }

        return metrics
    
if __name__ == "__main__":

    metric_calculator = SegmentationMetrics()

    prediction = torch.randn(

        4,

        1,

        512,

        512,

    )

    target = torch.randint(

        0,

        2,

        (

            4,

            1,

            512,

            512,

        ),

    ).float()

    metrics = metric_calculator(

        prediction,

        target,

    )

    print("=" * 70)
    print("BoneTumorAI Segmentation Metrics")
    print("=" * 70)
    print()

    print("Prediction Shape :", prediction.shape)

    print("Target Shape     :", target.shape)

    print()

    print(f"Dice Score : {metrics['dice']:.6f}")

    print(f"IoU        : {metrics['iou']:.6f}")

    print(f"Precision  : {metrics['precision']:.6f}")

    print(f"Recall     : {metrics['recall']:.6f}")

    print()

    print("=" * 70)