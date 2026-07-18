"""
=========================================================
Project : BoneTumorAI
File    : attention_unet.py
Purpose : Attention U-Net Architecture
Author  : Mahesh Kumar
=========================================================
"""

import torch
import torch.nn as nn

from models.segmentation.blocks.conv_block import ConvBlock
from models.segmentation.blocks.encoder_block import EncoderBlock
from models.segmentation.blocks.decoder_block import DecoderBlock


class AttentionUNet(nn.Module):
    """
    Attention U-Net Architecture

            Input
              │
              ▼
         Encoder Path
              │
              ▼
            Bridge
              │
              ▼
         Decoder Path
              │
              ▼
      Segmentation Head
              │
              ▼
           Output Mask
    """

    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 1,
    ):

        super().__init__()

        # --------------------------------------------------
        # Encoder
        # --------------------------------------------------

        self.encoder1 = EncoderBlock(
            input_channels,
            64,
        )

        self.encoder2 = EncoderBlock(
            64,
            128,
        )

        self.encoder3 = EncoderBlock(
            128,
            256,
        )

        self.encoder4 = EncoderBlock(
            256,
            512,
        )

        # --------------------------------------------------
        # Bridge
        # --------------------------------------------------

        self.bridge = ConvBlock(
            512,
            1024,
        )

        # --------------------------------------------------
        # Decoder
        # --------------------------------------------------

        self.decoder4 = DecoderBlock(
            in_channels=1024,
            skip_channels=512,
            out_channels=512,
        )

        self.decoder3 = DecoderBlock(
            in_channels=512,
            skip_channels=256,
            out_channels=256,
        )

        self.decoder2 = DecoderBlock(
            in_channels=256,
            skip_channels=128,
            out_channels=128,
        )

        self.decoder1 = DecoderBlock(
            in_channels=128,
            skip_channels=64,
            out_channels=64,
        )

        # --------------------------------------------------
        # Segmentation Head
        # --------------------------------------------------

        self.segmentation_head = nn.Conv2d(
            in_channels=64,
            out_channels=output_channels,
            kernel_size=1,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        # --------------------------------------------------
        # Encoder
        # --------------------------------------------------

        skip1, x = self.encoder1(x)

        skip2, x = self.encoder2(x)

        skip3, x = self.encoder3(x)

        skip4, x = self.encoder4(x)

        # --------------------------------------------------
        # Bridge
        # --------------------------------------------------

        x = self.bridge(x)

        # --------------------------------------------------
        # Decoder
        # --------------------------------------------------

        x = self.decoder4(
            x,
            skip4,
        )

        x = self.decoder3(
            x,
            skip3,
        )

        x = self.decoder2(
            x,
            skip2,
        )

        x = self.decoder1(
            x,
            skip1,
        )

        # --------------------------------------------------
        # Output
        # --------------------------------------------------

        return self.segmentation_head(x)


if __name__ == "__main__":

    model = AttentionUNet()

    x = torch.randn(
        1,
        3,
        512,
        512,
    )

    y = model(x)

    print("=" * 70)
    print("BoneTumorAI Attention U-Net")
    print("=" * 70)
    print()

    print("Input Shape  :", x.shape)

    print("Output Shape :", y.shape)

    print()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print(f"Total Parameters     : {total_parameters:,}")
    print(f"Trainable Parameters : {trainable_parameters:,}")

    print()
    print(model)
    print()
    print("=" * 70)