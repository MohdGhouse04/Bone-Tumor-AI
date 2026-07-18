"""
=========================================================
Project : BoneTumorAI
File    : conv_block.py
Purpose : Double Convolution Block for U-Net Architectures
Author  : Mahesh Kumar
=========================================================
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Double Convolution Block.

    Architecture
    ------------

    Conv2D
        ↓
    BatchNorm
        ↓
    ReLU
        ↓
    Conv2D
        ↓
    BatchNorm
        ↓
    ReLU
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                out_channels,
            ),

            nn.ReLU(
                inplace=True,
            ),

            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                out_channels,
            ),

            nn.ReLU(
                inplace=True,
            ),

        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return self.block(x)
    
if __name__ == "__main__":

    model = ConvBlock(

        in_channels=3,

        out_channels=64,

    )

    x = torch.randn(
        1,
        3,
        512,
        512,
    )

    y = model(x)

    print("=" * 70)
    print("BoneTumorAI ConvBlock")
    print("=" * 70)
    print()

    print("Input Shape  :", x.shape)

    print("Output Shape :", y.shape)

    print()

    print(model)

    print()
    print("=" * 70)