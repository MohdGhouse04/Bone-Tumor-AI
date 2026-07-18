"""
=========================================================
Project : BoneTumorAI
File    : decoder_block.py
Purpose : Decoder Block for Attention U-Net
Author  : Mahesh Kumar
=========================================================
"""

import torch
import torch.nn as nn

from models.segmentation.blocks.conv_block import ConvBlock
from models.segmentation.blocks.upsample_block import UpsampleBlock
from models.segmentation.attention.attention_block import (
    AttentionBlock,
)


class DecoderBlock(nn.Module):
    """
    Decoder Block

    Architecture
    ------------

            Decoder Feature
                    │
                    ▼
             Upsample Block
                    │
                    ▼
            Attention Gate
                    ▲
                    │
             Encoder Feature
                    │
                    ▼
              Concatenate
                    │
                    ▼
               Conv Block
                    │
                    ▼
                  Output
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ):

        super().__init__()

        self.upsample = UpsampleBlock(
            in_channels,
            out_channels,
        )

        self.attention = AttentionBlock(
            gating_channels=out_channels,
            skip_channels=skip_channels,
            intermediate_channels=out_channels // 2,
        )

        self.conv = ConvBlock(
            out_channels + skip_channels,
            out_channels,
        )

    def forward(
        self,
        decoder_features: torch.Tensor,
        encoder_features: torch.Tensor,
    ) -> torch.Tensor:

        decoder_features = self.upsample(
            decoder_features,
        )

        encoder_features = self.attention(
            decoder_features,
            encoder_features,
        )

        x = torch.cat(

            (
                encoder_features,
                decoder_features,
            ),

            dim=1,

        )

        x = self.conv(
            x,
        )

        return x
    
if __name__ == "__main__":

    decoder = DecoderBlock(

        in_channels=512,

        skip_channels=256,

        out_channels=256,

    )

    decoder_tensor = torch.randn(

        1,

        512,

        32,

        32,

    )

    encoder_tensor = torch.randn(

        1,

        256,

        64,

        64,

    )

    output = decoder(

        decoder_tensor,

        encoder_tensor,

    )

    print("=" * 70)
    print("BoneTumorAI Decoder Block")
    print("=" * 70)
    print()

    print("Decoder Input :", decoder_tensor.shape)

    print("Encoder Skip  :", encoder_tensor.shape)

    print("Output Shape  :", output.shape)

    print()

    print(decoder)

    print()

    print("=" * 70)