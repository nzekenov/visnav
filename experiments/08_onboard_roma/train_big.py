"""The control for train_truth.py: the same lesson for RoMa v2 with its own big encoder.

The encoder stays frozen and all six pairs of matching layers are trained, on the same photos with the same losses. This
shows how much of the gain comes from the training photos and how much from the small encoder. Writes NAME_matcher.pt.

It runs for a number of steps, not minutes, so that it can get as many as the small encoder had (2,988 + 2,989).
Usage: train_big.py NAME STEPS LR
"""

import os
import random
import sys
import time
from functools import partial

import cv2
import numpy as np
import torch
from slim import USED_LAYERS
from student import WEIGHTS, share_alike
from torch.utils.checkpoint import checkpoint
from train_truth import BATCH, PHOTOS, Pairs, average, example, keep_layers, loss_of, prepare


def main() -> None:
    from romav2 import RoMaV2

    name, steps, peak_lr = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    torch.manual_seed(int(os.environ.get("SEED", "0")))
    random.seed(0)
    sites = sorted({p.name.rsplit("_", 1)[0] for p in PHOTOS.glob("*_1.jpg")})
    random.shuffle(sites)
    held = [s for s in sites if not s.startswith("oam")][:36] + [s for s in sites if s.startswith("oamus")][:36]
    sites = [s for s in sites if s not in set(held) | share_alike()]
    net = RoMaV2()
    del net.f.blocks[USED_LAYERS:]
    net.requires_grad_(False)
    short = keep_layers(net.matcher, range(6)).requires_grad_(True)
    for block in short.mv_vit.blocks:  # recompute instead of storing: same numbers, less memory
        block.forward = partial(checkpoint, block.forward, use_reentrant=False)
    opt = torch.optim.AdamW(short.parameters(), lr=peak_lr, weight_decay=0.02, fused=True)
    loader = iter(torch.utils.data.DataLoader(Pairs(sites), BATCH, num_workers=14, pin_memory=True, prefetch_factor=4))
    rng, test = np.random.default_rng(0), []
    for site in held:
        test.append(example(cv2.imread(str(PHOTOS / f"{site}_0.jpg")), cv2.imread(str(PHOTOS / f"{site}_1.jpg")), rng))
    test = [prepare(torch.stack(t)) for t in zip(*test, strict=True)]
    start, step, best = time.time(), 0, float("inf")
    while (done := step / steps) < 1:
        for g in opt.param_groups:
            g["lr"] = peak_lr * min(1, step / 300) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * done)))
        batch = [prepare(x) for x in next(loader)]
        with torch.autocast("cuda", torch.bfloat16):
            _, move, sure, _ = loss_of(net, net.f, short, *batch)
            loss = move + 0.3 * sure
        loss.backward()
        if torch.isfinite(torch.nn.utils.clip_grad_norm_(short.parameters(), 1.0)):
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 200 == 0 or step in (1, steps):
            t = average(net, net.f, short, test)
            print(f"{(time.time() - start) / 60:5.1f} min, step {step}: unseen places {[round(v, 3) for v in t.tolist()]}", flush=True)
            score = float(t[1] + 0.3 * t[2])
            if score < best:
                best = score
                state = {k: v.half() if v.is_floating_point() and "omega" not in k else v
                         for k, v in short.state_dict().items()}  # fmt: skip
                torch.save({"pairs": list(range(6)), "state": state}, WEIGHTS / f"{name}_matcher.pt")
    print("steps", step, "best", round(best, 3), "peak GB", round(torch.cuda.max_memory_allocated() / 1e9, 1))


if __name__ == "__main__":
    main()
