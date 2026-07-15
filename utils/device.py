"""
=========================================================
Project : BoneTumorAI
File    : device.py
Purpose : Automatic device detection
=========================================================
"""

import torch


def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print(f"Using CUDA GPU : {torch.cuda.get_device_name(0)}")

        return device

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():

        print("Using Apple Metal (MPS)")

        return torch.device("mps")

    print("Using CPU")

    return torch.device("cpu")


if __name__ == "__main__":

    device = get_device()

    print(device)