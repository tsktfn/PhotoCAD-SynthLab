"""metal_aoi_defect network: DINOv2-ViT-B/14 + detail FPN (as pulltab v1/v2) + a stride-1 refinement head.

Surface defects are often 1-3 px wide (0.04 mm scratches in close-ups, pin-holes in full views). The pulltab
head ends at stride 2 and bilinearly upsamples logits, which blurs a 1-px scratch into a 2-px band. This
subclass keeps every pulltab module (so v2 weights warm-start everything except the classifier) and adds a
tiny full-resolution stem + a stride-1 fusion block before a new 6-class classifier.

Input  `image`  N x 3 x H x W float32, ImageNet-normalised RGB (H, W padded internally to a multiple of 14)
Output `logits` N x 6 x H x W  (0 background, 1 good_metal, 2 scratch, 3 dent_pit, 4 burr_chip, 5 stain_blister)
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"E:\PhotoCAD-SynthLab")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.seg_model import DINOv2DetailSegNet, _ConvGNAct  # noqa: E402  (read-only import of the legacy module)

AOI_CLASSES = ["background", "good_metal", "scratch", "dent_pit", "burr_chip", "stain_blister"]


class DINOv2AOINet(DINOv2DetailSegNet):
    def __init__(self, num_classes: int = 6, backbone_name: str = "facebook/dinov2-base", pretrained: bool = False,
                 fpn_dim: int = 192, dropout: float = 0.15):
        super().__init__(num_classes=num_classes, backbone_name=backbone_name, pretrained=pretrained, fpn_dim=fpn_dim, dropout=dropout)
        self.full_stem = nn.Sequential(_ConvGNAct(3, 24, k=3, s=1, p=1), _ConvGNAct(24, 24, k=3, s=1, p=1))
        self.fuse_s1 = nn.Sequential(_ConvGNAct(64 + 24, 48, k=3, s=1, p=1), _ConvGNAct(48, 48, k=3, s=1, p=1))
        self.classifier = nn.Conv2d(48, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        pad_h = (self.patch_size - H % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - W % self.patch_size) % self.patch_size
        x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x
        H_in, W_in = x_in.shape[-2], x_in.shape[-1]
        gh, gw = H_in // self.patch_size, W_in // self.patch_size

        f2, f4, f8 = self.detail_stem(x_in)
        hs = self.backbone(pixel_values=x_in, output_hidden_states=True, interpolate_pos_encoding=True).hidden_states
        n_spatial = gh * gw
        feats = []
        for idx, layer_i in enumerate(self.OUT_LAYERS):
            fmap = hs[layer_i][:, -n_spatial:, :].transpose(1, 2).reshape(B, -1, gh, gw)
            feats.append(F.interpolate(self.lat_projs[idx](fmap), size=f8.shape[-2:], mode="bilinear", align_corners=False))
        x8 = self.fuse_s8(torch.cat(feats + [f8], dim=1))
        x4 = self.fuse_s4(torch.cat([F.interpolate(x8, size=f4.shape[-2:], mode="bilinear", align_corners=False), f4], dim=1))
        x2 = self.fuse_s2(torch.cat([F.interpolate(x4, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], dim=1))
        x1 = self.fuse_s1(torch.cat([F.interpolate(x2, size=(H_in, W_in), mode="bilinear", align_corners=False), self.full_stem(x_in)], dim=1))
        logits = self.classifier(x1)
        if pad_h or pad_w:
            logits = logits[:, :, :H, :W]
        return logits


def build_aoi_model(device: torch.device | str = "cpu", warm_start: str | Path | None = None,
                    state_dict: dict | None = None) -> tuple[DINOv2AOINet, dict]:
    """state_dict: full AOI weights. warm_start: a pulltab checkpoint (read-only); all shape-compatible tensors
    are copied (backbone, detail stem, FPN), the new full-res head and 6-class classifier start fresh."""
    m = DINOv2AOINet(pretrained=False)
    info: dict = {}
    if state_dict is not None:
        m.load_state_dict(state_dict)
        info["loaded"] = "aoi_state_dict"
    elif warm_start is not None:
        ck = torch.load(str(warm_start), map_location="cpu", weights_only=False)  # read-only
        src = ck["model_state_dict"]
        own = m.state_dict()
        copied = {k: v for k, v in src.items() if k in own and own[k].shape == v.shape}
        m.load_state_dict(copied, strict=False)
        info = {"warm_start": str(warm_start), "warm_start_epoch": int(ck.get("epoch", -1)), "copied_tensors": len(copied),
                "fresh_tensors": sorted(k for k in own if k not in copied)}
    return m.to(device), info
