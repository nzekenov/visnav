"""The shared feature extractor of PiLoT v2 (arXiv 2606.31098, supplement II-A and Table I)."""

import timm
import torch
import torch.nn.functional as F
from torch import nn

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
STRIDES = (8, 4, 2)  # coarse to fine


class Up(nn.Module):
    def __init__(self, below: int, skip: int, out: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(below + skip, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(True),
                                 nn.Conv2d(out, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(True))  # fmt: skip

    def forward(self, x, skip):
        return self.net(torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))


class Net(nn.Module):
    """MobileOne-S0 up to its third stage, then three upsampling blocks, each giving descriptors and a confidence map."""

    def __init__(self, pretrained=True, widths=(128, 64, 32), dim=32):
        super().__init__()
        self.encoder = timm.create_model("mobileone_s0", pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        c = self.encoder.feature_info.channels()
        below = (c[3], *widths[:2])
        self.up = nn.ModuleList([Up(b, s, w) for b, s, w in zip(below, c[2::-1], widths, strict=True)])
        self.describe = nn.ModuleList([nn.Conv2d(w, dim, 3, padding=1) for w in widths])
        self.trust = nn.ModuleList([nn.Conv2d(w, 1, 1) for w in widths])
        self.register_buffer("mean", torch.tensor(MEAN)[None, :, None, None])
        self.register_buffer("std", torch.tensor(STD)[None, :, None, None])

    def forward(self, img):
        """img: 0 to 1. Returns [(descriptors, confidence)] at 1/8, 1/4 and 1/2 of the side."""
        *skips, x = self.encoder((img - self.mean) / self.std)
        out = []
        for up, describe, trust, skip in zip(self.up, self.describe, self.trust, skips[::-1], strict=True):
            x = up(x, skip)
            out.append((F.normalize(describe(x).float(), dim=1), trust(x).float().sigmoid()))
        return out
