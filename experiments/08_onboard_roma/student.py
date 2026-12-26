"""A small encoder for the live view that speaks the same language as RoMa v2's big one."""

import json

import torch
from torch import nn

from visnav.area import ROOT

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
WEIGHTS = ROOT / "data/models"


class Student(nn.Module):
    """DINOv2 ViT-S/14 (22M parameters) with a small head giving the two feature maps the matcher expects."""

    def __init__(self, taps=(5, 8, 11), hidden=1024, pretrained=True):
        super().__init__()
        self.vit = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", pretrained=pretrained, verbose=False)
        self.vit.mask_token = None
        self.taps = list(taps)
        width = self.vit.embed_dim * len(taps)
        self.head = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 2048))
        self.register_buffer("mean", torch.tensor(MEAN)[None, :, None, None])
        self.register_buffer("std", torch.tensor(STD)[None, :, None, None])

    def forward(self, img):
        """img: 0 to 1, side a multiple of 16. Returns two maps of 1024 channels at 1/16 of the side."""
        n = img.shape[-1] // 16
        x = nn.functional.interpolate(img, size=(n * 14, n * 14), mode="bilinear", align_corners=False, antialias=True)
        out = self.vit.get_intermediate_layers((x - self.mean) / self.std, n=self.taps)
        y = self.head(torch.cat(out, -1)).reshape(len(img), n, n, 2048)
        return [y[..., :1024], y[..., 1024:]]


def share_alike() -> set[str]:
    """Drone photos under CC BY-SA. Left out of training, so that nobody can say the network must carry that licence."""
    sources = json.loads((ROOT / "data/drone_test/sources.json").read_text())
    return {s["file"] for s in sources if "SA" in s["licence"]}


def load(name: str) -> Student:
    s = Student(pretrained=False)
    s.load_state_dict(torch.load(WEIGHTS / f"{name}.pt", map_location="cpu", weights_only=True))
    return s.eval().cuda()
