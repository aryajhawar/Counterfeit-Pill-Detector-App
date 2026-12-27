"""Frozen V5 trunk with separate texture, mid-level and global descriptors."""
import torch
from torch import nn
from torch.nn import functional as F

from pill_recognition.models.pill_cnn import PillCNN


class MultiScaleEncoder(nn.Module):
    dims = (128, 256, 512)

    def __init__(self, checkpoint):
        super().__init__()
        encoder = PillCNN(pretrained=False)
        encoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.backbone = encoder.backbone.requires_grad_(False).eval()

    @staticmethod
    def texture(x):
        # Pool interior activations. Avoid the padding near the edges of the crop.
        margin = x.shape[-1] // 7
        center = x[:, :, margin:-margin, margin:-margin]
        return F.normalize(center.square().mean((2, 3)).sqrt(), dim=1)

    def forward(self, images):
        net = self.backbone
        x = net.maxpool(net.relu(net.bn1(net.conv1(images))))
        layer2 = net.layer2(net.layer1(x))
        layer3 = net.layer3(layer2)
        global_features = F.normalize(net.avgpool(net.layer4(layer3)).flatten(1), dim=1)
        return torch.cat([self.texture(layer2), self.texture(layer3), global_features], dim=1)
