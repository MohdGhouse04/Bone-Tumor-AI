"""
=========================================================
Project : BoneTumorAI
File    : bce_dice_loss.py
Purpose : BCE + Dice Loss
Author  : Mahesh Kumar
=========================================================
"""

import torch
import torch.nn as nn

from losses.dice_loss import DiceLoss


class BCEDiceLoss(nn.Module):
    """
    Combined BCE + Dice Loss

    Total Loss = BCE + Dice
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
    ):

        super().__init__()

        self.bce_weight = bce_weight

        self.dice_weight = dice_weight

        self.bce = nn.BCEWithLogitsLoss()

        self.dice = DiceLoss()

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:

        bce_loss = self.bce(
            prediction,
            target,
        )

        dice_loss = self.dice(
            prediction,
            target,
        )

        total_loss = (

            self.bce_weight * bce_loss

            +

            self.dice_weight * dice_loss

        )

        return total_loss
    
if __name__ == "__main__":

    criterion = BCEDiceLoss()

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
    print("BoneTumorAI BCE + Dice Loss")
    print("=" * 70)
    print()

    print("Prediction Shape :", prediction.shape)

    print("Target Shape     :", target.shape)

    print()

    print(f"Combined Loss : {loss.item():.6f}")

    print()

    print("=" * 70)