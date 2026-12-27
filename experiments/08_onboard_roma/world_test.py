"""Locate unseen drone surveys from many countries on each country's own aerial photo. Rules: see world.py.

As in drone_test.py, the view is 150 m wide and turned by up to 6 degrees, and the map is 315 m wide and up to 55 m off. Every
view is also shown the map of the next place in the same country (or in the whole list when a country has only one).
Usage: world_test.py original | SIDE FINEST[:STUDENT] | lightglue NAME | lightglue loretta FOLDER WEIGHTS
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from check import make
from drone_test import GSD, SOURCE_GSD, solve

from visnav import navigator
from visnav.area import ROOT

VIEW_PX, STORED_GSD = 600, 0.2  # 150 m at 0.25; the stored drone picture is 180 m in 900 pixels

TEST = ROOT / "data/world_test"
sys.path.append(str(Path(__file__).parent.parent / "06_lightglue"))


def turned(img, deg):
    M = cv2.getRotationMatrix2D((449.5, 449.5), deg, STORED_GSD / GSD)
    M[:, 2] += VIEW_PX / 2 - 0.5 - 449.5
    return cv2.warpAffine(img, M, (VIEW_PX, VIEW_PX), flags=cv2.INTER_AREA)


def main() -> None:
    version = sys.argv[1:]
    if version[:2] == ["lightglue", "loretta"]:
        from loretta_test import LoRettaMatcher

        sys.path.append(f"{version[2]}/src")
        m = LoRettaMatcher(version[3])
        version = version[:2]
    elif version[0] == "lightglue":
        import matchers

        m = matchers.make(version[1])
    else:
        m = make(version, None, None, False)
    nav = navigator.Navigator(np.zeros((1, 4)), (0, 0), 1.0)
    names = sorted(p.name[:-6] for p in TEST.glob("*_0.jpg") if (TEST / f"{p.name[:-6]}_1.jpg").exists())
    k = SOURCE_GSD / GSD
    big = lambda n, which: cv2.resize(cv2.imread(str(TEST / f"{n}_{which}.jpg")), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    rng, rows = np.random.default_rng(0), []
    for i, name in enumerate(names):
        land = name.split("_")[0]
        x, y = json.loads((TEST / f"{name}.json").read_text())
        view = turned(cv2.imread(str(TEST / f"{name}_0.jpg")), rng.uniform(-6, 6))
        same = [n for n in names if n.startswith(land + "_")]
        other = same[(same.index(name) + 1) % len(same)] if len(same) > 1 else names[(i + 7) % len(names)]
        wrong = solve(nav, m, view, big(other, 1))
        for which in ("1", "old") if land == "france" else ("1",):
            fix, best, agree, n = solve(nav, m, view, big(name, which))
            far = lambda q, x=x, y=y: None if q is None else round(float(np.hypot(*(q - (x, y)))), 1)
            rows.append({"place": name, "land": land + "_old" * (which == "old"), "error_m": far(fix), "best_guess_m": far(best),
                         "agree": agree, "n": n, "wrong_accepted": wrong[0] is not None})  # fmt: skip
    out = {"version": " ".join(version)}
    lands = sorted({r["land"] for r in rows})
    for land in [*lands, "not_usa", "all"]:
        group = {"not_usa": [q for q in lands if q not in ("usa", "france_old")], "all": [q for q in lands if q != "france_old"]}
        r = [r for r in rows if r["land"] in group.get(land, [land])]
        e = np.array([q["error_m"] for q in r if q["error_m"] is not None])
        out[land] = {"places": len(r), "located": int((e < 25).sum()), "within_50m": int((e < 50).sum()),
                     "accepted_but_far": int((e >= 25).sum()), "median_m": round(float(np.median(e)), 1) if len(e) else None,
                     "wrong_map_accepted": sum(q["wrong_accepted"] for q in r)}  # fmt: skip
    (ROOT / f"runs/slim/world_{'_'.join(version)}.json").write_text(json.dumps({"test": "world", **out, "rows": rows}))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
