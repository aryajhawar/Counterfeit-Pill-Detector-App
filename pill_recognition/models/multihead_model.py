import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from pill_recognition.models.pill_cnn import PillCNN


class ArcFaceHead(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_classes,
        scale=32.0,
        margin=0.3
    ):

        super().__init__()

        self.scale = scale
        self.margin = margin

        self.weight = nn.Parameter(
            torch.empty(
                num_classes,
                embedding_dim
            )
        )

        nn.init.xavier_uniform_(
            self.weight
        )


    def forward(self, features, labels):

        features = F.normalize(
            features,
            dim=1
        )

        weights = F.normalize(
            self.weight,
            dim=1
        )

        cosine = F.linear(
            features,
            weights
        )

        target_cosine = cosine.gather(
            1,
            labels.unsqueeze(1)
        )

        target_cosine = target_cosine.clamp(
            -1 + 1e-7,
            1 - 1e-7
        )

        theta = torch.acos(
            target_cosine
        )

        adjusted_cosine = torch.cos(
            theta + self.margin
        )

        # Keep the angular margin monotonic

        threshold = math.cos(
            math.pi - self.margin
        )

        adjusted_cosine = torch.where(
            target_cosine > threshold,
            adjusted_cosine,
            target_cosine
            - math.sin(self.margin) * self.margin
        )

        logits = cosine.scatter(
            1,
            labels.unsqueeze(1),
            adjusted_cosine
        )

        return logits * self.scale


class MultiHeadPillCNN(nn.Module):

    def __init__(
        self,
        num_classes,
        embedding_dim=512
    ):

        super().__init__()

        self.encoder = PillCNN(
            pretrained=False
        )

        self.classifier = nn.Linear(
            embedding_dim,
            num_classes
        )

        self.arcface = ArcFaceHead(
            embedding_dim=embedding_dim,
            num_classes=num_classes
        )


    def forward(self, images, labels):

        features = self.encoder.encode(
            images
        )

        features = F.normalize(
            features,
            dim=1
        )

        classification_logits = (
            self.classifier(features) * 32.0
        )

        arcface_logits = self.arcface(
            features,
            labels
        )

        return {
            "features": features,
            "classification_logits": (
                classification_logits
            ),
            "arcface_logits": arcface_logits
        }