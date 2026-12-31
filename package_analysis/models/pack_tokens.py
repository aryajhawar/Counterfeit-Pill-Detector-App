"""Inference-only ViT-S/14 for Meta's frozen DINOv2 state dictionary."""

import hashlib

import torch
import torch.nn.functional as F

from package_analysis.training.pack_data import ROOT

PRETRAINED = ROOT / "weights/dinov2_vits14_pretrain.pth"
SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


class Tokens:
    def __init__(self, device):
        if hashlib.sha256(PRETRAINED.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Unexpected DINOv2 ViT-S/14 weights")
        self.weights = torch.load(PRETRAINED, map_location="cpu", weights_only=True)
        self.device = device
        self.dtype = torch.float16 if device != "cpu" else torch.float32
        self.weights = {k: v.to(device=device, dtype=self.dtype) for k, v in self.weights.items()}

    @torch.inference_mode()
    def __call__(self, images):
        w = self.weights

        def linear(x, key):
            return F.linear(x, w[key + ".weight"], w[key + ".bias"])

        def norm(x, key):
            return F.layer_norm(x, (384,), w[key + ".weight"], w[key + ".bias"], 1e-6)

        x = images.to(device=self.device, dtype=self.dtype)
        x = F.conv2d(x, w["patch_embed.proj.weight"], w["patch_embed.proj.bias"], stride=14)
        n, _, h, b = x.shape
        pos = w["pos_embed"]
        grid = pos[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37).float()
        grid = F.interpolate(
            grid, scale_factor=((h + 0.1) / 37, (b + 0.1) / 37), mode="bicubic", align_corners=False
        )
        patches = (x + grid.to(self.dtype)).flatten(2).transpose(1, 2)
        x = torch.cat(((w["cls_token"] + pos[:, :1]).expand(n, -1, -1), patches), 1)
        for i in range(12):
            layer = f"blocks.{i}."
            qkv = linear(norm(x, layer + "norm1"), layer + "attn.qkv")
            q, k, v = qkv.reshape(n, -1, 3, 6, 64).permute(2, 0, 3, 1, 4).unbind(0)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, -1, 384)
            x = x + linear(attn, layer + "attn.proj") * w[layer + "ls1.gamma"]
            mlp = F.gelu(linear(norm(x, layer + "norm2"), layer + "mlp.fc1"))
            x = x + linear(mlp, layer + "mlp.fc2") * w[layer + "ls2.gamma"]
        x = norm(x, "norm").float()
        return F.normalize(x[:, 0]), F.normalize(x[:, 1:], dim=-1).reshape(n, h, b, 384)
