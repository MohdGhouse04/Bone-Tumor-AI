"""
=========================================================
Project : BoneTumorAI
File    : upsample_block.py
Purpose : Upsampling Block for U-Net Architectures
Author  : Mahesh Kumar
=========================================================
"""

import torch
import torch.nn as nn


class UpsampleBlock(nn.Module):
    """
    Upsampling Block

    Architecture
    ------------

    ConvTranspose2D

            OR

    Bilinear Upsampling

    (Currently using ConvTranspose2D)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ):

        super().__init__()

        self.upsample = nn.ConvTranspose2d(

            in_channels=in_channels,

            out_channels=out_channels,

            kernel_size=2,

            stride=2,

        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return self.upsample(x)
    
if __name__ == "__main__":

    block = UpsampleBlock(

        in_channels=512,

        out_channels=256,

    )

    x = torch.randn(

        1,

        512,

        32,

        32,

    )

    y = block(x)

    print("=" * 70)
    print("BoneTumorAI Upsample Block")
    print("=" * 70)
    print()

    print("Input Shape  :", x.shape)

    print("Output Shape :", y.shape)

    print()

    print(block)

    print()

    print("=" * 70)