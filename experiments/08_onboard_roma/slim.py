"""RoMa v2 made small enough for a Jetson: same trained weights, less waste.

1. The image encoder has 24 layers but only the output of layers 12 and 18 is used: the last six are removed.
2. The map does not change, so its encoding is computed before take-off and only looked up in flight.
3. All weights are 16-bit; the original keeps half of them in 32-bit.
4. Points are read off a regular grid instead of the original's random draw, whose density estimate needs a large table.
5. Options: smaller images, and stopping before the finest refinement stages.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from romav2 import RoMaV2
from romav2.geometry import bhwc_interpolate

from visnav import matcher
from visnav.area import ROOT

USED_LAYERS = 18
WEIGHTS = ROOT / "data/models/romav2_slim.pt"


def export() -> None:
    """Write the slim weights once, on a big computer."""
    net = RoMaV2()
    del net.f.blocks[USED_LAYERS:]
    state = {k: v.half() if v.is_floating_point() and "omega" not in k else v for k, v in net.state_dict().items()}
    torch.save({k: v.cpu() for k, v in state.items()}, WEIGHTS)


def load(finest: int, short: str = "") -> RoMaV2:
    """Build the network without ever holding the full-size one on the GPU."""
    original = torch.hub.load_state_dict_from_url, RoMaV2.load_state_dict, RoMaV2.to
    torch.hub.load_state_dict_from_url = lambda *a, **k: None
    RoMaV2.load_state_dict = lambda self, *a, **k: None
    RoMaV2.to = lambda self, *a, **k: self
    try:
        with torch.device("meta"):
            import romav2.matcher as mm
            from romav2 import features

            devices = features.device, mm.device
            features.device = mm.device = torch.device("meta")
            try:
                net = RoMaV2()
            finally:
                features.device, mm.device = devices
    finally:
        torch.hub.load_state_dict_from_url, RoMaV2.load_state_dict, RoMaV2.to = original
    del net.f.blocks[USED_LAYERS:]
    state = torch.load(WEIGHTS, map_location="cpu", mmap=True, weights_only=True)
    torch.nn.Module.load_state_dict(net, state, assign=True)
    for size in (4, 2, 1):
        if size < finest:
            del net.refiners[str(size)]
    if not len(net.refiners):  # finest 8: the matching stage's own answer, already one point per 4 pixels
        del net.refiner_features
    if (WEIGHTS.parent / f"{short}_matcher.pt").exists():  # a matching stage with fewer layers, see train_truth.py
        saved = torch.load(WEIGHTS.parent / f"{short}_matcher.pt", map_location="cpu", weights_only=True)
        layers = net.matcher.mv_vit.blocks
        net.matcher.mv_vit.blocks = torch.nn.ModuleList([layers[2 * p + i] for p in saved["pairs"] for i in (0, 1)])
        net.matcher.load_state_dict(saved["state"], assign=True)
    net.eval().cuda()
    for part in [net.matcher, net.refiners, *([net.refiner_features] if len(net.refiners) else [])]:
        for m in part.modules():
            if "Norm" in type(m).__name__:  # tiny, and PyTorch computes these in 32-bit
                m.float()
    net.f.to(torch.bfloat16)
    return net


class SlimMatcher(matcher.Matcher):
    def __init__(self, onboard_map, cache=None, side: int = 512, finest: int = 1, remember_map: bool = True,
                 student: str = ""):  # fmt: skip
        super().__init__(onboard_map, cache)
        self.side, self.finest, self.remember = side, finest, remember_map
        self.net = load(finest, student)
        self.see = self.net.f  # encoder for the live view
        if student and (WEIGHTS.parent / f"{student}.pt").exists():  # else only the matching stage was trained
            from student import load as load_student

            self.see = load_student(student).to(torch.bfloat16)
        self.encoded = {}

    def picture(self, bgr):
        rgb = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).cuda().permute(2, 0, 1)[None].float() / 255
        return F.interpolate(rgb, size=(self.side, self.side), mode="bicubic", align_corners=False, antialias=True)

    def encode_map(self, ref):
        """The small picture stays in memory too: the refinement stages need it."""
        key = id(ref)
        if key not in self.encoded:
            img = self.picture(ref)
            value = (img * 255).round().byte().cpu(), [f.cpu() for f in self.net.f(img)]
            if not self.remember:
                return value
            self.encoded[key] = value
        return self.encoded[key]

    @torch.inference_mode()
    def _run(self, view, ref):
        small, fb = self.encode_map(ref)
        a, b = self.picture(view), small.cuda().float() / 255
        with torch.autocast("cuda", torch.bfloat16):
            warp, conf = self.warp(a, b, self.see(a), [f.cuda() for f in fb])
        return self.points(warp.float(), conf.float(), view.shape, ref.shape)

    def warp(self, a, b, fa, fb):
        net = self.net
        out = net.matcher(fa, fb, img_A=a, img_B=b, bidirectional=False)
        warp, conf = out["warp_AB"].float(), out["confidence_AB"].float()
        del out
        if not len(net.refiners):
            return warp, conf
        scale = torch.tensor((self.side / net.anchor_width, self.side / net.anchor_height), device="cuda")
        fine_a, fine_b = net.refiner_features(a), net.refiner_features(b)
        for name, refiner in net.refiners.items():
            size = (self.side // int(name),) * 2
            warp = bhwc_interpolate(warp, size=size, mode="bilinear", align_corners=False)
            conf = bhwc_interpolate(conf, size=size, mode="bilinear", align_corners=False)
            r = refiner(f_A=fine_a.pop(int(name)), f_B=fine_b.pop(int(name)), prev_warp=warp, prev_confidence=conf,
                        scale_factor=scale)  # fmt: skip
            warp, conf = r["warp"].float(), r["confidence"].float()
        return warp, conf

    def points(self, warp, conf, shape_a, shape_b):
        """About 4000 matches on a regular grid, in a fixed random order, weakest left out."""
        n = warp.shape[1]
        step = max(1, n // 64)
        i = torch.arange(step // 2, n, step, device="cuda")
        w = warp[0][i][:, i].reshape(-1, 2)
        c = conf[0][i][:, i, 0].sigmoid().reshape(-1)
        g = (i + 0.5) / n
        v, u = torch.meshgrid(g, g, indexing="ij")
        keep = (c > 0.05) & (w.abs().amax(1) < 1 - 1 / n)
        a = torch.stack([u.reshape(-1) * shape_a[1], v.reshape(-1) * shape_a[0]], 1)[keep].cpu().numpy()
        b = ((w + 1) / 2 * torch.tensor([shape_b[1], shape_b[0]], device="cuda"))[keep].cpu().numpy()
        order = np.random.default_rng(0).permutation(len(a))
        return a[order], b[order], c[keep].cpu().numpy()[order]


if __name__ == "__main__":
    export()
    print(WEIGHTS, round(WEIGHTS.stat().st_size / 1e6), "MB")
