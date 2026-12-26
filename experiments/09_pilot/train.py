"""Teach the feature extractor by running the solver and scoring where the ground points end up (equation 10).

The live picture is made from one photo of a place and the map from another photo of it, months or years apart, or a
drone survey against a public aerial photo (the data of experiment 08). The camera is up to 25 degrees off straight down.

Differences from the paper: 4 thousand places on one GPU for an hour or two, not 2.4 million pairs on eight; flat ground,
because the photos come without heights; the map piece is cut where the starting guess looks, as in flight, not at the
true pose; starting errors are 0 to 15 m and 0 to 15 degrees of heading, but only about 1.5 degrees of tilt, which the
motion sensors know well.

Usage: train.py NAME MINUTES [START]
"""

import random
import sys
import time

import cv2
import numpy as np
import torch
from ground import SIDE, corners_on_ground, cut
from net import STRIDES, Net
from solver import View, evaluate, project, sample, step

from visnav.area import ROOT

PHOTOS, WEIGHTS = ROOT / "data/fmow_train", ROOT / "data/models"
GSD, POINTS, BATCH = 0.35, 500, 16
DOWN = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])  # camera looking straight down, picture up = north


def rot(axis_angle):
    return cv2.Rodrigues(np.asarray(axis_angle, float))[0]


def example(a, b, rng):
    h, w = a.shape[:2]
    to_px = lambda q: np.column_stack([q[:, 0] / GSD + w / 2 - 0.5, h / 2 - 0.5 - q[:, 1] / GSD])  # metres from the middle
    flat = lambda q: np.zeros(len(q))
    extent = min(h, w) * GSD
    size = extent * rng.uniform(0.35, 0.7)  # ground seen by the picture's side
    f = rng.uniform(0.5, 1.2)
    room = max(extent / 2 - size * 0.45, 0)
    C = np.array([*rng.uniform(-room, room, 2), size * f])
    tilt, about = np.radians(25) * rng.random() ** 2, rng.uniform(0, 2 * np.pi)
    look = rot([tilt * np.cos(about), tilt * np.sin(about), 0])
    R = DOWN @ rot([0, 0, rng.uniform(-np.pi, np.pi)]) @ look
    C[:2] -= C[2] * (R[2] / -R[2, 2])[:2]  # keep the middle of the view on the photo
    K = np.array([f * SIDE, f * SIDE, SIDE / 2 - 0.5, SIDE / 2 - 0.5])
    (view,), _ = cut([a], to_px, corners_on_ground(R, C, K, flat))
    view = view.astype(np.float32)
    view = (view - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-30, 30, 3) * [1, 0.7, 1]
    if rng.random() < 0.5:
        view = cv2.GaussianBlur(view, (0, 0), rng.uniform(0.3, 1.5))
    view = np.clip(view + rng.standard_normal(view.shape, np.float32) * rng.uniform(0, 8), 0, 255).astype(np.uint8)
    # Starting guess, and the map piece it looks at.
    way, far = rng.uniform(0, 2 * np.pi), rng.uniform(0, 15)
    C0 = C + [far * np.cos(way), far * np.sin(way), rng.normal(0, 2)]
    R0 = rot([*np.radians(rng.normal(0, 1.5, 2)), 0]) @ R @ rot([0, 0, np.radians(rng.uniform(-15, 15))])
    inside = np.full((h, w), 255, np.uint8)
    (ref, ok), metres = cut([b, inside], to_px, corners_on_ground(R0, C0, K, flat))
    v, u = np.nonzero(ok > 250)
    pick = rng.choice(len(u), POINTS, replace=len(u) < POINTS) if len(u) else np.zeros(POINTS, int)
    px = np.column_stack([u, v])[pick].astype(float) if len(u) else np.zeros((POINTS, 2))
    X = np.column_stack([metres(px), np.zeros(POINTS)])
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x))
    pics = [t(i[:, :, ::-1]).permute(2, 0, 1) for i in (view, ref)]
    # Metres are counted from the starting guess, to keep numbers small for 32-bit arithmetic.
    o = np.array([*C0[:2], 0])
    rest = [R, -R @ (C - o), R0, -R0 @ (C0 - o), K, X - o, px]
    return *pics, *[t(x.astype(np.float32)) for x in rest], torch.tensor(len(u) > 2000)


def vary(pair, rng):
    """More variety from few places: both photos mirrored, each with its own colours, softness, shadows and covered spots."""
    if rng.random() < 0.5:
        pair = [np.ascontiguousarray(i[:, ::-1]) for i in pair]
    grey, out = rng.random() < 0.15, []
    for i in pair:
        h, w = i.shape[:2]
        x = 255 * (i.astype(np.float32) / 255) ** np.float32(rng.uniform(0.6, 1.6))
        x = x * np.float32(rng.uniform(0.75, 1.25, 3))
        plain = x.mean(2, keepdims=True)
        x = plain + (x - plain) * np.float32(0 if grey else rng.uniform(0.2, 1.5))
        if rng.random() < 0.4:  # soft shadows of clouds
            x *= cv2.resize(rng.uniform(0.45, 1.2, (4, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
        if rng.random() < 0.3:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 1.5))
        for _ in range(rng.integers(0, 5)):  # things that are there in one photo only
            a, b = rng.integers(0, h), rng.integers(0, w)
            x[a : a + rng.integers(10, h // 6), b : b + rng.integers(10, w // 6)] = rng.uniform(20, 235, 3)
        out.append(np.clip(x, 0, 255).astype(np.uint8))
    return out


class Pairs(torch.utils.data.IterableDataset):
    def __init__(self, sites):
        kinds = ((0.42, [s for s in sites if not s.startswith("oam")]), (0.46, [s for s in sites if s.startswith("oamus")]),
                 (0.12, [s for s in sites if s.startswith("oam_")]))  # fmt: skip
        self.share, self.kinds = zip(*kinds, strict=True)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([info.id, info.seed % 2**32])
        cv2.setNumThreads(0)
        while True:
            kind = self.kinds[rng.choice(3, p=self.share)]
            site, first = kind[rng.integers(len(kind))], int(rng.integers(2))
            second = first if rng.random() < 0.1 else 1 - first  # a few exact pairs, to learn precision
            a, b = (cv2.imread(str(PHOTOS / f"{site}_{k}.jpg")) for k in (first, second))
            yield example(*vary([a, b], rng), rng)


def views(net, a, b, K, X, px, good):
    """One View per level, for pictures of 0 to 255."""
    out = net(torch.cat([a, b]).float() / 255)
    n = len(a)
    valid = good[:, None].expand(n, X.shape[1])
    for (f, w), s in zip(out, STRIDES, strict=True):
        target = sample(f[n:], px[:, None], s)[:, 0]
        yield View(f[:n], w[:n], X, target, sample(w[n:], px[:, None], s)[:, 0, :, 0], valid, K, (SIDE, SIDE), s)


def pose_error(R, t, R1, t1):
    C, C1 = (-(r.transpose(-1, -2) @ q[..., None])[..., 0] for r, q in ((R, t), (R1, t1)))
    cos = (torch.einsum("...ij,...ij->...", R, R1) - 1) / 2
    return (C - C1).norm(dim=-1), torch.rad2deg(cos.clamp(-1, 1).acos())


def loss_of(net, batch, steps=3):
    a, b, R, t, R0, t0, K, X, px, good = batch
    with torch.autocast("cuda", torch.bfloat16, enabled=a.is_cuda):
        levels = list(views(net, a, b, K, X, px, good))
    R1, t1, total = R0[:, None], t0[:, None], 0.0
    true, Xc = project(R[:, None], t[:, None], K, X)
    seen = (((true > 0) & (true < SIDE - 1)).all(-1) & (Xc[..., 2] > 1))[:, 0] & good[:, None]
    with torch.autocast("cuda", enabled=False):
        for v in levels:
            R1, t1 = R1.detach(), t1.detach()
            for _ in range(steps):
                _, H, g = evaluate(R1, t1, v, None, 0.0)
                R1, t1 = step(R1, t1, H, g, H.new_full(H.shape[:2], 1e-2))
                off = (project(R1, t1, K, X)[0] - true)[:, 0]
                # Barron's loss with shape 0, turning from squared to logarithmic at 4 pixels.
                e = torch.log1p(0.5 * ((off / 4) ** 2).sum(-1))
                total = total + (e * seen).sum() / seen.sum().clamp(min=1) / (steps * len(levels))
    return total, pose_error(R, t, R1[:, 0], t1[:, 0])


def split():
    """The same 72 places are held back as in experiment 08."""
    sites = sorted({p.name.rsplit("_", 1)[0] for p in PHOTOS.glob("*_1.jpg")})
    random.Random(0).shuffle(sites)
    held = [s for s in sites if not s.startswith("oam")][:36] + [s for s in sites if s.startswith("oamus")][:36]
    return [s for s in sites if s not in set(held)], held


def main() -> None:
    name, minutes = sys.argv[1], float(sys.argv[2])
    torch.manual_seed(0)
    sites, held = split()
    rng = np.random.default_rng(0)
    read = lambda s, k: cv2.imread(str(PHOTOS / f"{s}_{k}.jpg"))
    test = [torch.stack(x).cuda() for x in zip(*[example(read(s, 0), read(s, 1), rng) for s in held], strict=True)]
    net = Net().cuda()
    if len(sys.argv) > 3:
        net.load_state_dict(torch.load(WEIGHTS / f"{sys.argv[3]}.pt", weights_only=True))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loader = iter(torch.utils.data.DataLoader(Pairs(sites), BATCH, num_workers=14, pin_memory=True, prefetch_factor=4))
    start, n, log, best, skipped = time.time(), 0, [], float("inf"), 0
    while (done := (time.time() - start) / 60 / minutes) < 1:
        for g in opt.param_groups:  # the paper divides by 4 at one third and two thirds; plus a short warm-up
            g["lr"] = 1e-3 * min(1, n / 200) * 0.25 ** int(done * 3)
        loss, (move, turn) = loss_of(net, [x.cuda(non_blocking=True) for x in next(loader)])
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)):
            opt.step()
        else:
            skipped += 1
        opt.zero_grad(set_to_none=True)
        log.append(loss.detach())
        n += 1
        if n % 500 == 0 or n == 1:
            net.eval()
            with torch.no_grad():
                r = [loss_of(net, [x[i : i + 24] for x in test]) for i in range(0, 72, 24)]
            net.train()
            score = float(torch.stack([x[0] for x in r]).mean())
            move, turn = (torch.cat([x[1][k] for x in r]) for k in (0, 1))
            hit = [round(float(((move < m) & (turn < m)).float().mean()), 2) for m in (1, 3, 5, 10)]
            print(f"{(time.time() - start) / 60:5.1f} min, step {n}: train {torch.stack(log).mean():.3f}, unseen {score:.3f}, "
                  f"median {move.median():.1f} m {turn.median():.1f} deg, within 1/3/5/10 {hit}", flush=True)  # fmt: skip
            log = []
            if score < best:
                best = score
                torch.save(net.state_dict(), WEIGHTS / f"{name}.pt")
    print("steps", n, "best", round(best, 3), "skipped", skipped, "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))


if __name__ == "__main__":
    main()
