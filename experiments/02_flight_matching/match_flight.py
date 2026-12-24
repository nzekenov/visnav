"""Locate frames from a simulated flight on the onboard map with RoMa v2.

Each frame is levelled into a north-up view using noisy attitude and height, then matched to a
map window centred on a wrong guess up to 60 m off. Every fourth usable frame is also matched
to a window from a different photo patch, to measure false matches.

python match_flight.py <run name>      (needs romav2 and a GPU)
"""

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GSD, FOCAL, W, H = 0.25, 640 / math.tan(1.74 / 2), 1280, 960
VIEW, WINDOW = 200, 330  # metres
rng = np.random.default_rng(1)
run = ROOT / "runs" / sys.argv[1]
m = np.load(ROOT / "data/astana/map.npz")
MAP, MASK, WEST, NORTH, PATCHES = m["bgr"], m["mask"], float(m["west"]), float(m["north"]), m["patches"]


def rot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def noise_rotation(deg_tilt, deg_yaw):
    r, p, y = np.radians(rng.normal(0, [deg_tilt, deg_tilt, deg_yaw]))
    return rot([1, r / 2, p / 2, y / 2] / np.linalg.norm([1, r / 2, p / 2, y / 2]))


def level(img, R, height):
    """North-up view of flat ground, VIEW metres wide, centred below the drone."""
    n = round(VIEW / GSD)
    corners = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    src = []
    for u, v in corners:
        ground = np.array([u * GSD - VIEW / 2, VIEW / 2 - v * GSD, -height])
        fwd, left, up = R.T @ ground
        src.append([W / 2 - FOCAL * left / -up, H / 2 - FOCAL * fwd / -up])
    P = cv2.getPerspectiveTransform(corners, np.float32(src))
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    return cv2.warpPerspective(img, P, (n, n), flags=flags)


def window(x, y):
    n = round(WINDOW / GSD)
    c, r = round((x - WEST) / GSD - n / 2), round((NORTH - y) / GSD - n / 2)
    big = np.zeros((n, n, 3), np.uint8)
    mask = np.zeros((n, n), np.uint8)
    r0, r1, c0, c1 = max(r, 0), min(r + n, MAP.shape[0]), max(c, 0), min(c + n, MAP.shape[1])
    big[r0 - r : r1 - r, c0 - c : c1 - c] = MAP[r0:r1, c0:c1]
    mask[r0 - r : r1 - r, c0 - c : c1 - c] = MASK[r0:r1, c0:c1]
    return big, mask, WEST + c * GSD, NORTH - r * GSD


def main():
    from romav2 import RoMaV2

    model = RoMaV2()
    truth = np.loadtxt(run / "poses.csv", delimiter=",", skiprows=1)
    files = sorted((run / "frames").glob("*.jpg"))
    usable = []
    for f in files:
        t = int(f.stem) / 1000
        if not truth[0, 0] < t < truth[-1, 0]:
            continue
        k = np.searchsorted(truth[:, 0], t)
        pose = truth[k - 1] + (truth[k] - truth[k - 1]) * (t - truth[k - 1, 0]) / (truth[k, 0] - truth[k - 1, 0])
        if pose[3] < 100:
            continue
        x, y, h = pose[1:4]
        a = VIEW / 2
        seen = max(
            max(0, min(x + a, p[2]) - max(x - a, p[0])) * max(0, min(y + a, p[3]) - max(y - a, p[1]))
            for p in PATCHES
        ) / VIEW**2
        usable.append((f, x, y, h, pose[4:8] / np.linalg.norm(pose[4:8]), seen))
    onmap = [u for u in usable if u[5] > 0.3]
    print(f"{len(usable)} frames at height, {len(onmap)} see at least 30% real photo")
    onmap = [onmap[i] for i in np.unique(np.linspace(0, len(onmap) - 1, 60).astype(int))]

    def locate(view, gx, gy):
        ref, mask, wx, ny = window(gx, gy)
        cv2.imwrite("/tmp/visnav_a.png", view)
        cv2.imwrite("/tmp/visnav_b.png", ref)
        out = model.sample(model.match("/tmp/visnav_a.png", "/tmp/visnav_b.png"), 3000)
        a, b = model.to_pixel_coordinates(out[0], *view.shape[:2], *ref.shape[:2])
        a, b, c = a.cpu().numpy(), b.cpu().numpy(), out[1].cpu().numpy().ravel()
        ij = np.clip(b.round().astype(int), 0, mask.shape[0] - 1)
        keep = (c > 0.3) & (mask[ij[:, 1], ij[:, 0]] > 0)
        if keep.sum() < 6:
            return 0, np.nan, np.nan
        A, inl = cv2.estimateAffinePartial2D(
            a[keep].astype(np.float32), b[keep].astype(np.float32),
            method=cv2.RANSAC, ransacReprojThreshold=8, maxIters=5000,
        )  # fmt: skip
        if A is None:
            return 0, np.nan, np.nan
        scale, turn = math.hypot(A[0, 0], A[1, 0]), math.degrees(math.atan2(A[1, 0], A[0, 0]))
        if not 0.9 < scale < 1.1 or abs(turn) > 10:  # height and heading are known
            return 0, np.nan, np.nan
        px = A @ np.array([view.shape[1] / 2, view.shape[0] / 2, 1])
        return int(inl.sum()), wx + px[0] * GSD, ny - px[1] * GSD

    rows, wrong, start = [], [], time.time()
    for i, (f, x, y, h, q, seen) in enumerate(onmap):
        R = noise_rotation(0.5, 2.0) @ rot(q)
        view = level(cv2.imread(str(f)), R, h + rng.normal(0, 1.5))
        guess = rng.uniform(-60, 60, 2)
        n, ex, ey = locate(view, x + guess[0], y + guess[1])
        rows.append((n, ex - x, ey - y, seen))
        if i % 4 == 0:
            far = [p for p in PATCHES if math.hypot((p[0] + p[2]) / 2 - x, (p[1] + p[3]) / 2 - y) > 450]
            p = far[rng.integers(len(far))]
            wrong.append(locate(view, (p[0] + p[2]) / 2, (p[1] + p[3]) / 2)[0])
        if time.time() - start > 75:
            break
    r = np.array(rows)
    limit = 300  # inliers; chosen from experiment 01 (wrong-place max 40, right-place median 2470)
    ok = r[:, 0] > limit
    e = np.hypot(r[:, 1], r[:, 2])
    res = {
        "frames": len(r), "accepted": int(ok.sum()), "median_m": float(np.median(e[ok])),
        "p90_m": float(np.percentile(e[ok], 90)), "max_m": float(e[ok].max()),
        "mean_offset_m": r[ok, 1:3].mean(0).round(2).tolist(),
        "accepted_if_view_over_60pct_photo": f"{int((ok & (r[:, 3] > 0.6)).sum())}/{int((r[:, 3] > 0.6).sum())}",
        "wrong_place_tests": len(wrong), "wrong_place_max_inliers": int(max(wrong)),
        "wrong_place_accepted": int((np.array(wrong) > limit).sum()),
    }  # fmt: skip
    print(json.dumps(res, indent=1))
    (run / "matching.json").write_text(json.dumps({**res, "rows": r.tolist()}))


main()
