"""Where were photos 06_0099 to 06_0184 of UAV-VisLoc really taken? Added on 2026-12-27, after the final test.

No version located any of them. Every fifth or so is matched here, both ways up, with squares all along the flight. Most lie where the
dataset puts the photo six numbers later. Usage: label_check.py PART, with PART from 0 to 3.
"""

import sys

import check  # noqa: F401
import cv2
import numpy as np
import torch
from final_test import GSD, Flight
from slim import SlimMatcher

part = int(sys.argv[1])
f = Flight("06")
m = SlimMatcher(None, None, 512, 8, False, "s1truth2")
num = [int(n[-8:-4]) for n in f.names]
want = [
    n
    for n in (99, 103, 108, 113, 118, 123, 128, 133, 138, 143, 148, 153, 158, 163, 165, 168, 173, 178, 181, 184, 110)
    if n in num
][part::4]
at = []
for c in f.center:
    if all(abs(c - q) > 90 for q in at):
        at.append(c)
flip = np.array([1, -1])
refs = []
with torch.inference_mode():
    for c in at:
        r = f.crop(c)
        img = m.picture(r)
        refs.append((r.shape, img, m.net.f(img)))
out = []
for n in want:
    v0 = f.view(num.index(n))
    best = []
    for t in (0, 2):
        v = np.rot90(v0, t).copy()
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            a = m.picture(v)
            fa = m.see(a)
        for c, (sh, img, fb) in zip(at, refs):
            with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
                w, q = m.warp(a, img, list(fa), list(fb))
            with torch.inference_mode():
                A, B, C = m.points(w.float(), q.float(), v.shape, sh)
            k = C > 0.3
            A, B = A[k][:1500], B[k][:1500]
            if len(A) < 100:
                continue
            A = (A - 300) * GSD * flip
            B = (B - sh[0] / 2) * GSD * flip
            cv2.setRNGSeed(0)
            M, i = cv2.estimateAffinePartial2D(
                A.astype(np.float32), B.astype(np.float32), method=cv2.RANSAC, ransacReprojThreshold=3
            )
            if M is None or i.sum() < 200 or i.mean() < 0.5:
                continue
            p = c + complex(*M[:, 2])
            best.append(
                (
                    int(i.sum()),
                    round(float(i.mean()), 2),
                    t * 90,
                    round(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), 1),
                    round(float(np.hypot(M[0, 0], M[1, 0])), 2),
                    p,
                )
            )
    best.sort(key=lambda b: -b[0] * b[1])
    if best:
        p = best[0][5]
        j = int(np.argmin(abs(f.center - p)))
        rec = f.center[num.index(n)]
        same = sum(abs(b[5] - p) < 20 for b in best)
        print(
            n,
            "found",
            best[0][:5],
            "squares agreeing",
            same,
            "of",
            len(best),
            "| off by",
            round(abs(p - rec)),
            "m",
            (round((p - rec).real), round((p - rec).imag)),
            "| nearest record",
            num[j],
            round(abs(f.center[j] - p)),
            "m",
            flush=True,
        )
    else:
        print(n, "not found", flush=True)
