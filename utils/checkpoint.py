"""
=========================================================
Project : BoneTumorAI
File    : checkpoint.py
Purpose : Save and load training checkpoints
=========================================================
"""

from pathlib import Path
import torch

from utils.paths import EXPERIMENTS_DIR


CHECKPOINT_DIR = EXPERIMENTS_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def save_checkpoint(
    model,
    optimizer,
    epoch,
    loss,
    filename="checkpoint.pth"
):
    """
    Save model checkpoint.
    """

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "loss": loss
    }

    save_path = CHECKPOINT_DIR / filename

    torch.save(checkpoint, save_path)

    print(f"Checkpoint saved → {save_path}")


def load_checkpoint(
    model,
    optimizer,
    filename="checkpoint.pth"
):
    """
    Load model checkpoint.
    """

    checkpoint_path = CHECKPOINT_DIR / filename

    if not checkpoint_path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    epoch = checkpoint["epoch"]

    loss = checkpoint["loss"]

    print(f"Checkpoint loaded ← {checkpoint_path}")

    return model, optimizer, epoch, loss


if __name__ == "__main__":

    print("=" * 60)

    print("Checkpoint Utility Ready")

    print("=" * 60)

    print(f"Checkpoint Directory:\n{CHECKPOINT_DIR}")