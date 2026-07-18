"""
=========================================================
Project : BoneTumorAI
File    : encoder_block.py
Purpose : Encoder Block for U-Net Architectures
Author  : Mahesh Kumar
=========================================================
"""

import torch
import torch.nn as nn

from models.segmentation.blocks.conv_block import ConvBlock


class EncoderBlock(nn.Module):
    """
    Encoder Block

    Architecture
    ------------

    Input
      │
      ▼
    ConvBlock
      │
      ├────────► Skip Connection
      │
      ▼
    MaxPool2D
      │
      ▼
    Output
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ):

        super().__init__()

        self.conv = ConvBlock(
            in_channels,
            out_channels,
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
        )

    def forward(
        self,
        x: torch.Tensor,
    ):

        skip = self.conv(x)

        pooled = self.pool(skip)

        return skip, pooled
    
if __name__ == "__main__":

    encoder = EncoderBlock(

        in_channels=3,

        out_channels=64,

    )

    x = torch.randn(
        1,
        3,
        512,
        512,
    )

    skip, pooled = encoder(x)

    print("=" * 70)
    print("BoneTumorAI Encoder Block")
    print("=" * 70)
    print()

    print("Input Shape   :", x.shape)

    print("Skip Shape    :", skip.shape)

    print("Pooled Shape  :", pooled.shape)

    print()

    print(encoder)

    print()

    print("=" * 70)