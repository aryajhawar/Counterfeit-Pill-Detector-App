import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet18, ResNet18_Weights

class PillCNN(nn.Module):

    def __init__(self, pretrained=True):

        super().__init__()

        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = resnet18(weights=weights)

        self.feature_dim = self.backbone.fc.in_features

        self.backbone.fc = nn.Identity()

    def encode(self, image):

        features = self.backbone(image)

        features = F.normalize(
            features,
            p=2,
            dim=1
        )

        return features

    def forward(self, front, back):

        front_features = self.encode(front)

        back_features = self.encode(back)

        combined = torch.cat(
            [front_features, back_features],
            dim=1
        )

        combined = F.normalize(
            combined,
            p=2,
            dim=1
        )

        return combined