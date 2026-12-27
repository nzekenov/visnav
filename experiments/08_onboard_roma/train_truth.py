"""Second lesson for the small encoder: the right answer instead of the big network's answer.

train.py teaches it to copy RoMa v2, also where RoMa v2 is wrong. Here both pictures of a place are georeferenced, so it
is known where every point belongs. The network is taught that, and its confidence is taught to say whether its own
answer is right. Half of the views get black edges, like a real photo laid out north up. Some hang far
over the edge of the map and some are shown the map of a lookalike place: there the right confidence is none.

If the big network is sure of itself and disagrees with the georeference as a whole, the pair is taken to be badly
georeferenced and the big network's answer is used. The version that does best on 72 unseen places is kept.

With PAIRS the matching stage is shortened too: of its six pairs of layers (one across the two pictures, one within
each) the best PAIRS are kept and trained along with the encoder.

With TARGET=copy in the environment everything stays the same, the pictures, black edges, lookalike maps, loss and time,
but the lesson is the big network's own answer. This is the control for what the true positions are worth. Fixed before
it was trained: it is compared with s1truth2, which has the same start, seed and schedule, on the final test (955 photos,
located within 50 m, 95% range of the paired difference) and on the 165 surveys. If that range includes zero, the true
positions are not what makes the difference and no text may say so. The result is reported either way.

Usage: [TARGET=copy] train_truth.py NAME MINUTES START LR [PAIRS]
"""

import copy
import itertools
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

SIDE, BATCH, WRONG = 512, 12, 4
PHOTOS = ROOT / "data/fmow_train"
COPY = os.environ.get("TARGET") == "copy"


class Pairs(torch.utils.data.IterableDataset):
    def __init__(self, sites):
        # Surveys outside the USA have only one picture, which is then matched to itself: easy, so used less.
        kinds = ((0.4, [s for s in sites if not s.startswith("oam")]), (0.45, [s for s in sites if s.startswith("oamus")]),
                 (0.15, [s for s in sites if s.startswith("oam_")]))  # fmt: skip
        self.share, self.kinds = zip(*kinds, strict=True)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([info.id, info.seed % 2**32])
        cv2.setNumThreads(0)
        while True:
            kind = self.kinds[rng.choice(3, p=self.share)]
            site = kind[rng.integers(len(kind))]
            first = int(rng.integers(2))
            a, b = (cv2.imread(str(PHOTOS / f"{site}_{k}.jpg")) for k in (first, 1 - first))
            yield example(a, b, rng)


def example(a, b, rng):
    h, w = a.shape[:2]
    m = min(h, w)
    hang = rng.random() < 0.4  # the view may hang far over the map's edge, as in flight
    big = (rng.uniform(0.55, 0.8) if hang else rng.uniform(0.75, 1.0)) * m
    cx, cy = (rng.uniform(big / 2, s - big / 2) for s in (w, h))
    small = big * rng.uniform(0.45, 0.8)
    room = (big - small) / 2
    reach = room + 0.42 * small if hang else room * 1.2
    vx, vy = cx + rng.uniform(-reach, reach), cy + rng.uniform(-reach, reach)

    def cut(img, x, y, size, turn):
        M = cv2.getRotationMatrix2D((x, y), turn, SIDE / size)
        M[:, 2] += [SIDE / 2 - x, SIDE / 2 - y]
        return cv2.warpAffine(img, M, (SIDE, SIDE), flags=cv2.INTER_AREA if size > SIDE else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT), M  # fmt: skip

    quarter = float(rng.integers(4) * 90)  # both turned alike: only variety, north stays roughly shared
    a, Ma = cut(np.rot90(a, int(quarter / 90)).copy(), *spin(vx, vy, w, h, quarter), small, rng.normal(0, 4))
    b, Mb = cut(np.rot90(b, int(quarter / 90)).copy(), *spin(cx, cy, w, h, quarter), big, 0.0)
    a = a.astype(np.float32)
    a = (a - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-30, 30, 3) * [1, 0.7, 1]
    if rng.random() < 0.5:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.3, 1.5))
    a = np.clip(a + rng.standard_normal(a.shape, np.float32) * rng.uniform(0, 8), 0, 255).astype(np.uint8)
    seen = np.full((SIDE, SIDE), 255, np.uint8)
    if rng.random() < 0.5:
        size = SIDE * rng.uniform(0.6, 1.1), SIDE * rng.uniform(0.5, 0.85)
        middle = SIDE / 2 + rng.normal(0, 25, 2)
        seen = np.zeros_like(seen)
        cv2.fillPoly(seen, [cv2.boxPoints((middle, size, rng.uniform(0, 360))).astype(np.int32)], 255)
    ground = np.rot90(np.full((h, w), 255, np.uint8), int(quarter / 90)).copy()
    seen = np.minimum(seen, cv2.warpAffine(ground, Ma, (SIDE, SIDE), flags=cv2.INTER_NEAREST))
    a = a * (seen[..., None] > 0)
    # Where each point of the view lies on the map: view -> place -> map, both in -1 to 1.
    t = np.vstack([Mb, [0, 0, 1]]) @ np.linalg.inv(np.vstack([Ma, [0, 0, 1]]))
    c = (SIDE - 1) / 2
    to_unit, from_unit = np.diag([2 / SIDE, 2 / SIDE, 1.0]), np.diag([SIDE / 2, SIDE / 2, 1.0])
    to_unit[:2, 2], from_unit[:2, 2] = -c * 2 / SIDE, c
    t = torch.from_numpy((to_unit @ t @ from_unit)[:2].astype(np.float32))
    pictures = [torch.from_numpy(i[:, :, ::-1].copy()).permute(2, 0, 1) for i in (a, b)]
    return *pictures, torch.from_numpy(seen)[None], t


def spin(x, y, w, h, deg):
    """Where a point lands after np.rot90."""
    return {0: (x, y), 90: (y, w - x), 180: (w - x, h - y), 270: (h - y, x)}[int(deg)]


def loss_of(net, student, short, a, b, seen, t):
    apart = torch.zeros(len(a), dtype=torch.bool, device=a.device)
    with torch.no_grad():
        ta, tb = net.f(a), net.f(b)
        if len(a) > WRONG:  # some views get the map of the place that looks most like theirs: nothing may be matched
            look = F.normalize(tb[-1].float().mean((1, 2)), dim=-1)
            like = (look @ look.T).fill_diagonal_(-1)
            order = torch.arange(len(a), device=a.device)
            order[-WRONG:] = like[-WRONG:].argmax(1)
            apart[-WRONG:] = True
            b, tb = b[order], [f[order] for f in tb]
        ref = net.matcher(list(ta), list(tb), img_A=a, img_B=b, bidirectional=False)
        warp, conf = ref["warp_AB"].float(), ref["confidence_AB"].float().sigmoid()
        n = warp.shape[1]
        g = (torch.arange(n, device=a.device) + 0.5) / n * 2 - 1
        y, x = torch.meshgrid(g, g, indexing="ij")
        grid = torch.stack([x, y, torch.ones_like(x)], -1)
        truth = torch.einsum("bij,hwj->bhwi", t, grid)
        known = F.interpolate(seen, size=(n, n), mode="area").permute(0, 2, 3, 1) > 0.9
        known &= truth.abs().amax(-1, keepdim=True) < 1
        known &= ~apart[:, None, None, None]
        # Two places can be neighbours that share ground. If the big network finds the view there, leave the pair out.
        shared = apart & ((conf > 0.5).float().mean((1, 2, 3)) > 0.05)
        off = (warp - truth).norm(dim=-1, keepdim=True)
        for k in range(len(a)):
            sure = known[k] & (conf[k] > 0.5)
            if sure.float().mean() > 0.05 and off[k][sure].median() > 0.08:  # 4 % of the map's side
                truth[k], known[k] = warp[k], known[k] & (conf[k] > 0.5)
        if COPY:
            truth = warp
    sa = student(a)
    feat = sum(F.mse_loss(s.float(), t.float()) / t.float().var() for s, t in zip(sa, ta, strict=True)) / 2
    out = short(list(sa), list(tb), img_A=a, img_B=b, bidirectional=False)
    d = (out["warp_AB"].float() - truth).norm(dim=-1, keepdim=True)
    if COPY:  # as in train.py: every point counts as much as the big network trusts it, and its confidence is the target
        sure = F.binary_cross_entropy_with_logits(out["confidence_AB"].float(), conf)
        good = conf > 0.5
        close = (d[good] < 0.04).float().mean() if good.any() else d.sum() * 0
        return feat, (conf * d / (d + 0.1)).sum() / conf.sum().clamp(min=1), sure, close
    # Large errors count no more than medium ones: some ground has really changed and cannot be matched.
    move = (d / (d + 0.1))[known].mean() if known.any() else d.sum() * 0
    right = (known & (d.detach() < 0.04)).float()
    sure = F.binary_cross_entropy_with_logits(out["confidence_AB"].float(), right, reduction="none").mean((1, 2, 3))
    sure = sure[~shared].mean()
    return feat, move, sure, right[known].mean() if known.any() else right.sum()


def keep_layers(matcher, pairs):
    m = copy.deepcopy(matcher)
    m.mv_vit.blocks = torch.nn.ModuleList([m.mv_vit.blocks[2 * p + i] for p in pairs for i in (0, 1)])
    return m


@torch.no_grad()
def average(net, student, short, test):
    with torch.autocast("cuda", torch.bfloat16):
        return torch.stack([torch.stack(loss_of(net, student, short, *x))
                            for x in zip(*(i.split(BATCH) for i in test), strict=True)]).mean(0)  # fmt: skip


def prepare(x):
    x = x.cuda(non_blocking=True)
    return x.float() / 255 if x.dtype == torch.uint8 else x


def main() -> None:
    from romav2 import RoMaV2

    name, minutes, start_from, peak_lr = sys.argv[1], float(sys.argv[2]), sys.argv[3], float(sys.argv[4])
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
    student.load_state_dict(torch.load(WEIGHTS / f"{start_from}.pt", weights_only=True))
    groups = [{"params": student.vit.parameters(), "lr": peak_lr / 5}, {"params": student.head.parameters(), "lr": peak_lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.02, fused=True)
    loader = iter(torch.utils.data.DataLoader(Pairs(sites), BATCH, num_workers=14, pin_memory=True, prefetch_factor=4))
    rng = np.random.default_rng(0)
    test = []
    for site in held:
        test.append(example(cv2.imread(str(PHOTOS / f"{site}_0.jpg")), cv2.imread(str(PHOTOS / f"{site}_1.jpg")), rng))
    test = [prepare(torch.stack(t)) for t in zip(*test, strict=True)]
    print(f"{len(sites)} places, {sum(p.numel() for p in student.parameters()) / 1e6:.0f}M parameters", flush=True)
    short, pairs = net.matcher, list(range(6))
    if (WEIGHTS / f"{start_from}_matcher.pt").exists():  # go on with a stage that is already shortened
        saved = torch.load(WEIGHTS / f"{start_from}_matcher.pt", weights_only=True)
        pairs = saved["pairs"]
        short = keep_layers(net.matcher, pairs)
        short.load_state_dict(saved["state"])
    elif len(sys.argv) > 5:
        student.eval()
        scores = []
        for p in itertools.combinations(range(6), int(sys.argv[5])):
            v = average(net, student, keep_layers(net.matcher, p), test)
            scores.append((float(v[1] + 0.3 * v[2]), p))
        print("layer pairs, best first:", [(round(s, 3), p) for s, p in sorted(scores)[:5]], flush=True)
        pairs = list(min(scores)[1])
        short = keep_layers(net.matcher, pairs)
    if short is not net.matcher:
        short.requires_grad_(True)
        groups.append({"params": short.parameters(), "lr": peak_lr})
        opt = torch.optim.AdamW(groups, weight_decay=0.02, fused=True)
        student.train()
    start, step, log, best = time.time(), 0, [], float("inf")
    while (done := (time.time() - start) / 60 / minutes) < 1:
        ramp = min(1, step / 300) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * done)))
        for g, base in zip(opt.param_groups, (peak_lr / 5, peak_lr, peak_lr)[: len(groups)], strict=True):
            g["lr"] = base * ramp
        batch = [prepare(x) for x in next(loader)]
        with torch.autocast("cuda", torch.bfloat16):
            feat, move, sure, close = loss_of(net, student, short, *batch)
            loss = 0.3 * feat + move + 0.3 * sure
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        if torch.isfinite(norm):
            opt.step()
        opt.zero_grad(set_to_none=True)
        log.append(torch.stack([feat, move, sure, close]).detach())
        step += 1
        if step % 200 == 0 or step == 1:
            student.eval()
            t = average(net, student, short, test)
            student.train()
            r = torch.stack(log).mean(0).tolist()
            log = []
            print(f"{(time.time() - start) / 60:5.1f} min, step {step}: train {[round(v, 3) for v in r]}, "
                  f"unseen places {[round(v, 3) for v in t.tolist()]}", flush=True)  # fmt: skip
            score = float(t[1] + 0.3 * t[2])
            if score < best:
                best = score
                torch.save(student.state_dict(), WEIGHTS / f"{name}.pt")
                if short is not net.matcher:
                    state = {k: v.half() if v.is_floating_point() and "omega" not in k else v
                             for k, v in short.state_dict().items()}  # fmt: skip
                    torch.save({"pairs": pairs, "state": state}, WEIGHTS / f"{name}_matcher.pt")
    print("steps", step, "best", round(best, 3), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))


if __name__ == "__main__":
    main()
