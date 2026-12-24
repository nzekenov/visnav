"""Start and goal pairs for the planner experiment, chosen by a rule fixed before any flight.

Points are drawn at random inside the box around all photo patches. A pair is used if it is at
least 1.5 km long, the direct line is predicted to exceed the error limit, and the planner finds a
route that does not. The first six such pairs are flown, each both ways in the same conditions.
"""

from itertools import pairwise

import numpy as np

from visnav import planner
from visnav.area import ASTANA

LIMIT_M = 35.0
CASES = 6


def cases() -> list[dict]:
    q = np.load(ASTANA.dir / "map.npz")["patches"].astype(float)
    sites = [((p[0] + p[2]) / 2, (p[1] + p[3]) / 2) for p in q]
    lo, hi = q[:, :2].min(0), q[:, 2:].max(0)
    rng = np.random.default_rng(200)
    out, tried = [], 0
    while len(out) < CASES:
        a, b = rng.uniform(lo, hi, (2, 2)).round()
        if np.hypot(*(b - a)) < 1500:
            continue
        tried += 1
        direct = planner.predicted_error(a, b, q, planner.FIX_STD_M)[1]
        if direct <= LIMIT_M:
            continue
        via = planner.plan(a, b, q, LIMIT_M)
        if via is None:
            continue
        route = [tuple(map(float, p)) for p in (a, *(sites[i] for i in via), b)]
        worst, error = 0.0, planner.FIX_STD_M
        for p, r in pairwise(route):
            error, w = planner.predicted_error(p, r, q, error)
            worst = max(worst, w)
        out.append({
            "case": len(out) + 1, "pairs_tried": tried,
            "direct": [route[0], route[-1]], "patches": route,
            "predicted_direct_m": round(direct, 1), "predicted_patches_m": round(worst, 1),
            "km_direct": round(planner.length([a, b]) / 1000, 2),
            "km_patches": round(planner.length(route) / 1000, 2),
        })  # fmt: skip
    return out


if __name__ == "__main__":
    for c in cases():
        print(c)
