"""Teach the small encoder to replace RoMa v2's big one for the live view, while the map keeps the big one.

Each example is one place on two dates: a turned, zoomed and recoloured cut of the first plays the drone's view, the
second plays the map. The student is asked for the same features as the big encoder, and for features that make RoMa
v2's own (frozen) matcher give the same answer. No labels are needed.

Usage: train.py NAME MINUTES [weight of the matching loss]
"""

import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from slim import USED_LAYERS
from student import WEIGHTS, Student, share_alike

from visnav.area import ROOT

SIDE, BATCH, LR = 512, 12, 3e-4
PHOTOS = ROOT / "data/fmow_train"


class Pairs(torch.utils.data.IterableDataset):
    def __init__(self, sites):
        # Half of the examples from drone surveys and half from satellites, however many places there are of each.
        # American surveys come with a second, independent photo, so they are used twice as often as other surveys.
        drone = [s for s in sites if s.startswith("oam")]
        self.kinds = [k for k in ([s for s in sites if not s.startswith("oam")],
                                  drone + [s for s in drone if s.startswith("oamus")]) if k]  # fmt: skip

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([info.id, info.seed % 2**32])
        cv2.setNumThreads(0)
        while True:
            kind = self.kinds[rng.integers(len(self.kinds))]
            site = kind[rng.integers(len(kind))]
            first = int(rng.integers(2))
            a, b = (cv2.imread(str(PHOTOS / f"{site}_{k}.jpg")) for k in (first, 1 - first))
            yield example(a, b, rng)


def example(a, b, rng):
    h, w = a.shape[:2]
    m = min(h, w)
    big = rng.uniform(0.75, 1.0) * m  # the map cut, then a view of about half to four fifths of it
    cx, cy = (rng.uniform(big / 2, s - big / 2) for s in (w, h))
    small = big * rng.uniform(0.45, 0.8)
    room = (big - small) / 2
    vx, vy = cx + rng.uniform(-room, room) * 1.2, cy + rng.uniform(-room, room) * 1.2

    def cut(img, x, y, size, turn):
        M = cv2.getRotationMatrix2D((x, y), turn, SIDE / size)
        M[:, 2] += [SIDE / 2 - x, SIDE / 2 - y]
        return cv2.warpAffine(img, M, (SIDE, SIDE), flags=cv2.INTER_AREA if size > SIDE else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)  # fmt: skip

    quarter = float(rng.integers(4) * 90)  # both turned alike: only variety, north stays roughly shared
    a = cut(np.rot90(a, int(quarter / 90)).copy(), *spin(vx, vy, w, h, quarter), small, rng.normal(0, 4))
    b = cut(np.rot90(b, int(quarter / 90)).copy(), *spin(cx, cy, w, h, quarter), big, 0.0)
    a = a.astype(np.float32)
    a = (a - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-30, 30, 3) * [1, 0.7, 1]
    if rng.random() < 0.5:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 1.5))
    a = np.clip(a + rng.standard_normal(a.shape, np.float32) * rng.uniform(0, 8), 0, 255).astype(np.uint8)
    return tuple(torch.from_numpy(i[:, :, ::-1].copy()).permute(2, 0, 1) for i in (a, b))


def spin(x, y, w, h, deg):
    """Where a point lands after np.rot90."""
    return {0: (x, y), 90: (y, w - x), 180: (w - x, h - y), 270: (h - y, x)}[int(deg)]


def features_only(net, student, a):
    with torch.no_grad():
        ta = net.f(a)
    return sum(F.mse_loss(s.float(), t.float()) / t.float().var() for s, t in zip(student(a), ta, strict=True)) / 2


def loss_of(net, student, a, b):
    with torch.no_grad():
        ta, tb = net.f(a), net.f(b)
        ref = net.matcher(list(ta), list(tb), img_A=a, img_B=b, bidirectional=False)
        warp, conf = ref["warp_AB"].float(), ref["confidence_AB"].float().sigmoid()
    sa = student(a)
    feat = sum(F.mse_loss(s.float(), t.float()) / t.float().var() for s, t in zip(sa, ta, strict=True)) / 2
    out = net.matcher(list(sa), list(tb), img_A=a, img_B=b, bidirectional=False)
    d = (out["warp_AB"].float() - warp).norm(dim=-1, keepdim=True)
    move = (conf * (d**2 + 1e-4).sqrt()).sum() / conf.sum().clamp(min=1)
    sure = F.binary_cross_entropy_with_logits(out["confidence_AB"].float(), conf)
    with torch.no_grad():
        good = conf > 0.5
        close = (d[good] < 2 * 3 / 32).float().mean() if good.any() else torch.zeros((), device=a.device)
    return feat, move, sure, close


def main() -> None:
    from romav2 import RoMaV2

    name, minutes = sys.argv[1], float(sys.argv[2])
    start_from = sys.argv[3] if len(sys.argv) > 3 else None
    weight = float(sys.argv[4]) if start_from else 0.0
    peak_lr = float(sys.argv[5]) if start_from else LR
    torch.manual_seed(int(os.environ.get("SEED", "0")))  # the held-back places below never change
    random.seed(0)
    sites = sorted({p.name.rsplit("_", 1)[0] for p in PHOTOS.glob("*_1.jpg")})
    random.shuffle(sites)
    held = [s for s in sites if not s.startswith("oam")][:36] + [s for s in sites if s.startswith("oamus")][:36]
    sites = [s for s in sites if s not in set(held) | share_alike()]
    net = RoMaV2()
    del net.f.blocks[USED_LAYERS:]
    net.requires_grad_(False)
    student = Student().cuda()
    if start_from:
        student.load_state_dict(torch.load(WEIGHTS / f"{start_from}.pt", weights_only=True))
    groups = [{"params": student.vit.parameters(), "lr": peak_lr / 5}, {"params": student.head.parameters(), "lr": peak_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.02, fused=True)
    loader = iter(torch.utils.data.DataLoader(Pairs(sites), BATCH, num_workers=14, pin_memory=True, prefetch_factor=4))
    rng = np.random.default_rng(0)
    test = []
    for site in held:
        test.append(example(cv2.imread(str(PHOTOS / f"{site}_0.jpg")), cv2.imread(str(PHOTOS / f"{site}_1.jpg")), rng))
    test = [torch.stack(t).cuda().float() / 255 for t in zip(*test, strict=True)]
    print(f"{len(sites)} places, {sum(p.numel() for p in student.parameters()) / 1e6:.0f}M parameters", flush=True)
    start, step, log, best = time.time(), 0, [], float("inf")
    while (done := (time.time() - start) / 60 / minutes) < 1:
        ramp = min(1, step / 300) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * done)))
        for g, base in zip(opt.param_groups, (peak_lr / 5, peak_lr), strict=True):
            g["lr"] = base * ramp
        a, b = (x.cuda(non_blocking=True).float() / 255 for x in next(loader))
        with torch.autocast("cuda", torch.bfloat16):
            if weight == 0:
                loss = feat = features_only(net, student, a)
                move = sure = close = torch.zeros((), device="cuda")
            else:
                feat, move, sure, close = loss_of(net, student, a, b)
                loss = feat + weight * (move + 0.2 * sure)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        if torch.isfinite(norm):
            opt.step()
        opt.zero_grad(set_to_none=True)
        log.append(torch.stack([feat, move, sure, close]).detach())
        step += 1
        if step % (500 if weight == 0 else 200) == 0 or step == 1:
            student.eval()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                t = torch.stack([torch.stack(loss_of(net, student, x, y))
                                 for x, y in zip(*(i.split(BATCH) for i in test), strict=True)]).mean(0)  # fmt: skip
            student.train()
            r = torch.stack(log).mean(0).tolist()
            log = []
            print(f"{(time.time() - start) / 60:5.1f} min, step {step}: train {[round(v, 3) for v in r]}, "
                  f"unseen places {[round(v, 3) for v in t.tolist()]}", flush=True)  # fmt: skip
            score = float(t[1] + 0.2 * t[2])
            if score < best:
                best = score
                torch.save(student.state_dict(), WEIGHTS / f"{name}.pt")
    print("steps", step, "best", round(best, 3), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))


if __name__ == "__main__":
    main()
