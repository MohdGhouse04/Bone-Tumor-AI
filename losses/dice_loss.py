"""
=========================================================
Project : BoneTumorAI
File    : dice_loss.py
Purpose : Dice Loss for Medical Image Segmentation
Author  : Mahesh Kumar
=========================================================
"""

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """
    Dice Loss

    Dice =

            2 * (Prediction ∩ Target)
    -----------------------------------------
        Prediction + Target

    Loss = 1 - Dice
    """

    def __init__(
        self,
        smooth: float = 1e-6,
    ):

        super().__init__()

        self.smooth = smooth

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        prediction = torch.sigmoid(
            prediction,
        )

        prediction = prediction.view(
            prediction.size(0),
            -1,
        )

        target = target.view(
            target.size(0),
            -1,
        )

        intersection = (
            prediction * target
        ).sum(
            dim=1,
        )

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

        loss = 1.0 - dice

        return loss.mean()
    
if __name__ == "__main__":

    criterion = DiceLoss()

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

    loss = criterion(

        prediction,

        target,

    )

    print("=" * 70)
    print("BoneTumorAI Dice Loss")
    print("=" * 70)
    print()

    print("Prediction Shape :", prediction.shape)

    print("Target Shape     :", target.shape)

    print()

    print(f"Dice Loss : {loss.item():.6f}")

    print()

    print("=" * 70)