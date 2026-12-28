"""Separate packaging ResNet. No dependence on the pill encoder or OCR."""
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


class PackagingScreen(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.head = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 1))

    def encode(self, image):
        return self.encoder(image)

    def classify(self, features):
        return self.head(features).squeeze(-1)

    def forward(self, image):
        return self.classify(self.encode(image))
