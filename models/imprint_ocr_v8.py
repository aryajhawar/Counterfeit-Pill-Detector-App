"""Fully convolutional character detector for embossed and printed imprints."""
import string

import cv2
import numpy as np
from torch import nn

ALPHABET = string.digits + string.ascii_uppercase
STRIDE = 4


def normalize_imprint(gray):
    """Suppress shading across the pill, retaining local stroke contrast."""
    gray = gray.astype(np.float32)
    high = cv2.GaussianBlur(gray, (0, 0), .55) - cv2.GaussianBlur(gray, (0, 0), 3.2)
    return high / np.sqrt(cv2.GaussianBlur(high * high, (0, 0), 5) + 1.5)


def block(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class CharacterDetector(nn.Module):
    """Class zero is background. Classes 1 through 36 are explicit characters."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            block(1, 16), nn.MaxPool2d(2),
            block(16, 32), block(32, 32), nn.MaxPool2d(2),
            block(32, 64), block(64, 64), block(64, 64), block(64, 64),
            nn.Conv2d(64, len(ALPHABET) + 1, 1),
        )

    def forward(self, images):
        return self.net(images)
