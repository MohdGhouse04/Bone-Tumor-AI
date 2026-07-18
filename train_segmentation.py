"""
=========================================================
Project : BoneTumorAI
File    : train_segmentation.py
Purpose : Train Attention U-Net on BTXRD
=========================================================
"""

import torch

from utils.paths import PROJECT_ROOT

from bone_datasets.loaders.dataloader import (
    SegmentationDataLoader,
)

from models.segmentation.attention_unet import (
    AttentionUNet,
)

from losses.bce_dice_loss import (
    BCEDiceLoss,
)

from training.trainer import (
    Trainer,
)


# =========================================================
# Training Configuration
# =========================================================

IMAGE_SIZE = (512, 512)

BATCH_SIZE = 4

LEARNING_RATE = 1e-4

EPOCHS = 100

NUM_WORKERS = 0

PIN_MEMORY = False

SHUFFLE = True


# =========================================================
# Device Selection
# =========================================================

if torch.cuda.is_available():

    device = torch.device("cuda")

elif torch.backends.mps.is_available():

    device = torch.device("mps")

else:

    device = torch.device("cpu")


def main():

    print("=" * 70)
    print("BoneTumorAI Segmentation Training")
    print("=" * 70)
    print()

    print(f"Device : {device}")

    if device.type == "cuda":
        print("Backend : NVIDIA CUDA 🚀")

    elif device.type == "mps":
        print("Backend : Apple Metal Performance Shaders (MPS) 🚀")

    else:
        print("Backend : CPU")

    print()

    # =====================================================
    # Dataset
    # =====================================================

    print("Creating DataLoaders...")
    print()

    loader_builder = SegmentationDataLoader(

        dataset_root=(

            PROJECT_ROOT
            / "datasets"
            / "processed"
            / "btxrd"

        ),

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        shuffle=SHUFFLE,

        num_workers=NUM_WORKERS,

        pin_memory=PIN_MEMORY,

    )

    train_loader, validation_loader, test_loader = (

        loader_builder.create()

    )

    # =====================================================
    # Model
    # =====================================================

    print("Creating Attention U-Net...")
    print()

    model = AttentionUNet()

    # =====================================================
    # Loss
    # =====================================================

    print("Creating BCE + Dice Loss...")
    print()

    criterion = BCEDiceLoss()

    # =====================================================
    # Optimizer
    # =====================================================

    print("Creating Adam Optimizer...")
    print()

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE,

    )

    # =====================================================
    # Trainer
    # =====================================================

    print("Creating Trainer...")
    print()

    trainer = Trainer(

        model=model,

        train_loader=train_loader,

        validation_loader=validation_loader,

        criterion=criterion,

        optimizer=optimizer,

        device=device,

        checkpoint_directory=(

            PROJECT_ROOT
            / "checkpoints"

        ),

    )

    # =====================================================
    # Start Training
    # =====================================================

    print("Starting Training...")
    print()

    trainer.train(

        epochs=EPOCHS,

    )


if __name__ == "__main__":

    main()