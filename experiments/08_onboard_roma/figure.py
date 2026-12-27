"""Three real drone photos laid on the aerial photo where the network says they belong. Usage: figure.py SIDE FINEST:STUDENT OUT.jpg

Ohio photos (CC0) on USGS imagery (public domain). Only photos that this version located and the original did not.
"""

import json
import sys

import cv2
import numpy as np
from check import make
from run import MAP_HALF_M, SEARCH_M, VIEW_M, Map, attitude, load_view, photos, reference

from visnav import matcher
from visnav.area import ROOT


def main() -> None:
    version, out = sys.argv[1:3], sys.argv[3]
    matcher.VIEW_M = VIEW_M
    ref, shots, m, rng = reference(), photos(), make(version, None, None, False), np.random.default_rng(0)
    old, new = (json.loads((ROOT / f"runs/slim/photos_{v}.json").read_text())["rows"] for v in ("original", "_".join(version)))
    good = [i for i in range(len(shots)) if old[i][0] is None and new[i][0] is not None]
    chosen, seen = [good[int(len(good) * q)] for q in (0.15, 0.5, 0.85)], {}
    run = m._run
    m._run = lambda view, crop: seen.update(view=view) or run(view, crop)
    rows, G = [], matcher.GSD
    for i, p in enumerate(shots):
        guess = p["xy"] + rng.uniform(-SEARCH_M, SEARCH_M, 2)  # the same rule as in check.py, other draws
        if i not in chosen:
            continue
        m.map = Map(ref, guess)
        a, b, conf = m.match("", load_view(p, 0), attitude(p), p["h"], 0)
        keep = conf > 0.3
        A, _ = cv2.estimateAffinePartial2D(a[keep], b[keep], method=cv2.RANSAC, ransacReprojThreshold=3.0)
        crop, _, west, north = m.map.crops[0]
        crop, view = crop.copy(), seen["view"]
        n = view.shape[0]
        # view pixel -> metres from the drone -> metres on the map -> pixel of the map square
        px = np.float32([[0, 0], [n, 0], [0, n]])
        at = ((px - n / 2) * G * [1, -1]) @ A[:, :2].T + A[:, 2]
        M = cv2.getAffineTransform(px, np.float32(np.column_stack([(at[:, 0] - west) / G, (north - at[:, 1]) / G])))
        size, plain = crop.shape[1::-1], crop.copy()
        mask = cv2.erode((view.max(2) > 0).astype(np.uint8), np.ones((5, 5)))
        laid, on = cv2.warpAffine(view, M, size), cv2.warpAffine(mask, M, size)
        crop[on > 0] = laid[on > 0]
        edge, _ = cv2.findContours(on, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop, [max(edge, key=cv2.contourArea)], -1, (0, 220, 255), 5)
        print(p["file"].name, "error m", round(new[i][0], 1), "middle", at.mean(0).round(), "of", MAP_HALF_M)
        rows.append(np.hstack([cv2.copyMakeBorder(cv2.resize(x, (420, 420), interpolation=cv2.INTER_AREA), 6, 6, 6, 6,
                                                  cv2.BORDER_CONSTANT, value=(255, 255, 255)) for x in (view, plain, crop)]))  # fmt: skip
    head = np.full((46, rows[0].shape[1], 3), 255, np.uint8)
    for k, text in enumerate(("Drone photo", "Map it carries", "Where the network puts it")):
        cv2.putText(head, text, (8 + k * 432, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.imwrite(out, np.vstack([head, *rows]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
