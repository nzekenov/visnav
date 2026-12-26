"""Locate real drone pictures on public aerial photos, at American places never used for training.

The view is a 150 m cut of the drone's survey, turned by up to 6 degrees; the map is the 315 m aerial photo. The view's
centre is up to 55 m from the map's. Truth is the survey's own georeference, which may be several metres off, so
"located" means accepted by the project's unchanged rule and within 25 m. Each view is also shown the map of another
place, where any accepted answer is false. Usage: drone_test.py original | SIDE FINEST[:STUDENT] | lightglue NAME, then --edges
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from check import make

from visnav import navigator
from visnav.area import ROOT

TEST = ROOT / "data/drone_test"
SOURCE_GSD, GSD = 0.35, 0.25
VIEW_M, SHIFT_M = 150.0, 55.0
EDGES = "--edges" in sys.argv
sys.path.append(str(Path(__file__).parent.parent / "06_lightglue"))


def cut(img, east, north, turn):
    """A north-up square of the picture, centred at metres east/north of its middle, then turned."""
    n = round(VIEW_M / GSD)
    c = (img.shape[1] / 2 + east / SOURCE_GSD - 0.5, img.shape[0] / 2 - north / SOURCE_GSD - 0.5)
    M = cv2.getRotationMatrix2D(c, turn, SOURCE_GSD / GSD)
    M[:, 2] += [n / 2 - 0.5 - c[0], n / 2 - 0.5 - c[1]]
    return cv2.warpAffine(img, M, (n, n), flags=cv2.INTER_LINEAR)


def solve(nav, m, view, ref):
    a, b, conf = m._run(view, ref)
    a, b, conf = a[:1500], b[:1500], conf[:1500]
    flip = np.array([1, -1])
    a = (a - view.shape[0] / 2) * GSD * flip
    b = (b - ref.shape[0] / 2) * GSD * flip
    cv2.setRNGSeed(0)
    fix = nav._solve(a.astype(np.float32), b.astype(np.float32), conf)
    from matchers import geometry

    keep = conf > 0.3
    best, _, agree = geometry(a[keep].astype(np.float32), b[keep].astype(np.float32))
    return None if fix is None else fix[0], best, agree, int(keep.sum())


def main() -> None:
    version = [a for a in sys.argv[1:] if a != "--edges"]
    if version[0] == "lightglue":
        import matchers

        m = matchers.make(version[1])
    else:
        m = make(version, None, None, False)
    nav = navigator.Navigator(np.zeros((1, 4)), (0, 0), 1.0)
    names = sorted(p.name[:-6] for p in TEST.glob("*_0.jpg"))
    pairs = [[cv2.imread(str(TEST / f"{n}_{k}.jpg")) for k in (0, 1)] for n in names]
    k = SOURCE_GSD / GSD
    maps = [cv2.resize(p[1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) for p in pairs]
    rng, rows = np.random.default_rng(0), []
    for i, (drone, _) in enumerate(pairs):
        x, y = rng.uniform(-SHIFT_M, SHIFT_M, 2)
        view = cut(drone, x, y, rng.uniform(-6, 6))
        if EDGES:  # black around the picture, as when a real photo is laid out north up
            n, turn = view.shape[0], float(np.random.default_rng(i).uniform(0, 360))
            frame = cv2.boxPoints(((n / 2, n / 2), (138 / GSD, 104 / GSD), turn))
            view = view * cv2.fillPoly(np.zeros((n, n, 1), np.uint8), [frame.astype(np.int32)], 1)
        fix, false = solve(nav, m, view, maps[i]), solve(nav, m, view, maps[(i + 7) % len(maps)])
        (fix, best, agree, n), (false, _, wrong_agree, wrong_n) = fix, false
        far = lambda q, x=x, y=y: None if q is None else round(float(np.hypot(*(q - (x, y)))), 1)
        rows.append({"best_guess_m": far(best), "agree": agree, "n": n, "wrong_agree": wrong_agree, "wrong_n": wrong_n,
                     "place": names[i], "error_m": None if fix is None else round(float(np.hypot(*(fix - (x, y)))), 1),
                     "wrong_map_accepted": false is not None})  # fmt: skip
    err = np.array([r["error_m"] for r in rows if r["error_m"] is not None])
    out = {"version": " ".join(version), "places": len(rows), "located": int((err < 25).sum()),
           "accepted_but_far": int((err >= 25).sum()), "median_m": round(float(np.median(err)), 1) if len(err) else None,
           "wrong_map_accepted": sum(r["wrong_map_accepted"] for r in rows)}  # fmt: skip
    (ROOT / "runs/slim").mkdir(exist_ok=True)
    (ROOT / f"runs/slim/dronetest_{'_'.join(version)}{'_edges' * EDGES}.json").write_text(json.dumps({"test": "drone_test", **out, "rows": rows}))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
