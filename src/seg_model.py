"""Lightweight DINOv2-ViT-B/14 + High-Res Spatial Detail FPN Segmentation Network.

100% Apache-2.0 / BSD permissive components:
  - Backbone: facebook/dinov2-base (ViT-B/14, Apache-2.0, self-supervised on 142M real images)
  - Multi-scale 4-layer semantic pyramid (blocks 3, 6, 9, 12) + SegFormer-style fusion
  - Lightweight 3-stage high-res CNN detail branch (strides 2, 4, 8) for 1-px hole/bevel precision
  - Supports arbitrary input resolutions divisible by 14 (e.g., 672x672 train, 1022x1022 infer)
    and clean PyTorch / ONNX export.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Dinov2Config, Dinov2Model


class _ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, groups: int = 8):
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DetailStem(nn.Module):
    """Lightweight high-resolution spatial detail branch (strides 2, 4, 8)."""

    def __init__(self):
        super().__init__()
        self.s2 = nn.Sequential(
            _ConvGNAct(3, 32, k=3, s=2, p=1),
            _ConvGNAct(32, 32, k=3, s=1, p=1),
        )
        self.s4 = nn.Sequential(
            _ConvGNAct(32, 64, k=3, s=2, p=1),
            _ConvGNAct(64, 64, k=3, s=1, p=1),
        )
        self.s8 = nn.Sequential(
            _ConvGNAct(64, 128, k=3, s=2, p=1),
            _ConvGNAct(128, 128, k=3, s=1, p=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f2 = self.s2(x)
        f4 = self.s4(f2)
        f8 = self.s8(f4)
        return f2, f4, f8


class DINOv2DetailSegNet(nn.Module):
    """DINOv2-ViT-B/14 multi-scale semantic pyramid + high-res detail fusion head."""

    OUT_LAYERS = (3, 6, 9, 12)  # 1-indexed hidden_states from 12-layer ViT-B/14

    def __init__(
        self,
        num_classes: int = 5,
        backbone_name: str = "facebook/dinov2-base",
        pretrained: bool = True,
        fpn_dim: int = 192,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone_name
        self.patch_size = 14

        if pretrained:
            self.backbone = Dinov2Model.from_pretrained(backbone_name)
        else:
            cfg = Dinov2Config.from_pretrained(backbone_name)
            self.backbone = Dinov2Model(cfg)

        hidden_dim = int(self.backbone.config.hidden_size)  # 768 for dinov2-base
        self.detail_stem = _DetailStem()

        # Project 4 intermediate ViT token maps -> fpn_dim
        self.lat_projs = nn.ModuleList(
            [_ConvGNAct(hidden_dim, fpn_dim, k=1, s=1, p=0) for _ in self.OUT_LAYERS]
        )

        # Multi-scale All-MLP / FPN semantic fusion at 1/8 resolution
        self.fuse_s8 = nn.Sequential(
            _ConvGNAct(fpn_dim * len(self.OUT_LAYERS) + 128, 256, k=3, s=1, p=1),
            nn.Dropout2d(dropout),
            _ConvGNAct(256, 192, k=3, s=1, p=1),
        )

        # High-res detail refinement at 1/4 resolution
        self.fuse_s4 = nn.Sequential(
            _ConvGNAct(192 + 64, 128, k=3, s=1, p=1),
            nn.Dropout2d(dropout * 0.7),
            _ConvGNAct(128, 128, k=3, s=1, p=1),
        )

        # Crisp edge refinement at 1/2 resolution -> 5-class logits
        self.fuse_s2 = nn.Sequential(
            _ConvGNAct(128 + 32, 64, k=3, s=1, p=1),
            _ConvGNAct(64, 64, k=3, s=1, p=1),
        )
        self.classifier = nn.Conv2d(64, num_classes, kernel_size=1)

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not freeze

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input x: (B, 3, H, W) ImageNet-normalized; returns (B, C, H, W) logits."""
        B, _, H, W = x.shape

        # Pad gently if H or W is not a multiple of 14
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        if pad_h > 0 or pad_w > 0:
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            x_in = x
        H_in, W_in = x_in.shape[-2], x_in.shape[-1]
        gh, gw = H_in // self.patch_size, W_in // self.patch_size

        # 1. High-res CNN spatial detail features
        f2, f4, f8 = self.detail_stem(x_in)

        # 2. DINOv2 multi-scale semantic token maps
        outputs = self.backbone(
            pixel_values=x_in,
            output_hidden_states=True,
            interpolate_pos_encoding=True,
        )
        hs = outputs.hidden_states
        # DINOv2 has 1 CLS token (+ optional register tokens if any); take last gh*gw spatial tokens
        n_spatial = gh * gw
        s8_size = f8.shape[-2:]
        vit_feats = []
        for idx, layer_i in enumerate(self.OUT_LAYERS):
            tok = hs[layer_i][:, -n_spatial:, :]  # (B, gh*gw, D)
            fmap = tok.transpose(1, 2).reshape(B, -1, gh, gw)
            fmap = self.lat_projs[idx](fmap)
            fmap = F.interpolate(fmap, size=s8_size, mode="bilinear", align_corners=False)
            vit_feats.append(fmap)

        # 3. Progressive coarse-to-fine fusion with spatial detail branch
        x8 = self.fuse_s8(torch.cat(vit_feats + [f8], dim=1))
        x4 = F.interpolate(x8, size=f4.shape[-2:], mode="bilinear", align_corners=False)
        x4 = self.fuse_s4(torch.cat([x4, f4], dim=1))
        x2 = F.interpolate(x4, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        x2 = self.fuse_s2(torch.cat([x2, f2], dim=1))
        logits = self.classifier(x2)
        logits = F.interpolate(logits, size=(H_in, W_in), mode="bilinear", align_corners=False)

        if pad_h > 0 or pad_w > 0:
            logits = logits[:, :, :H, :W]
        return logits
