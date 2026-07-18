"""
=========================================================
Project : BoneTumorAI
File    : attention_block.py
Purpose : Attention Gate for Attention U-Net
Author  : Mahesh Kumar
=========================================================
"""

import torch
import torch.nn as nn


class AttentionBlock(nn.Module):
    """
    Attention Gate.

    Inputs
    ------

    g : Decoder feature map

    x : Encoder skip feature map

    Output
    ------

    Refined skip feature map.
    """

    def __init__(
        self,
        gating_channels: int,
        skip_channels: int,
        intermediate_channels: int,
    ):

        super().__init__()

        self.W_g = nn.Sequential(

            nn.Conv2d(
                gating_channels,
                intermediate_channels,
                kernel_size=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                intermediate_channels,
            ),

        )

        self.W_x = nn.Sequential(

            nn.Conv2d(
                skip_channels,
                intermediate_channels,
                kernel_size=1,
                bias=False,
            ),

            nn.BatchNorm2d(
                intermediate_channels,
            ),

        )

        self.psi = nn.Sequential(

            nn.Conv2d(
                intermediate_channels,
                1,
                kernel_size=1,
                bias=False,
            ),

            nn.BatchNorm2d(1),

            nn.Sigmoid(),

        )

        self.relu = nn.ReLU(
            inplace=True,
        )

    def forward(
        self,
        gating: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:

        gating_features = self.W_g(
            gating,
        )

        skip_features = self.W_x(
            skip,
        )

        attention = self.relu(

            gating_features + skip_features

        )

        attention = self.psi(
            attention,
        )

        return skip * attention
    
if __name__ == "__main__":

    attention = AttentionBlock(

        gating_channels=256,

        skip_channels=256,

        intermediate_channels=128,

    )

    gating = torch.randn(

        1,

        256,

        64,

        64,

    )

    skip = torch.randn(

        1,

        256,

        64,

        64,

    )

    output = attention(
        gating,
        skip,
    )

    print("=" * 70)
    print("BoneTumorAI Attention Block")
    print("=" * 70)
    print()

    print("Gating Shape :", gating.shape)

    print("Skip Shape   :", skip.shape)

    print("Output Shape :", output.shape)

    print()

    print(attention)

    print()

    print("=" * 70)