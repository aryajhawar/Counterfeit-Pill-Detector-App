import torch
import torchvision
import numpy as np
import pandas as pd
import cv2
import sklearn


def main():
    print("All libraries imported successfully!")

    print("PyTorch version:", torch.__version__)
    print("Torchvision version:", torchvision.__version__)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Computing device:", device)

    tensor = torch.tensor([1.0, 2.0, 3.0]).to(device)

    print("Test tensor:", tensor)
    print("Environment setup complete!")


if __name__ == "__main__":
    main()
