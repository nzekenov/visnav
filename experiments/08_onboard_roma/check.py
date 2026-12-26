"""Does the slim network still find the right places? Usage: check.py photos|FLIGHT_SEED original | SIDE FINEST[:STUDENT]"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from visnav import matcher, navigator, replay
from visnav.area import ROOT

HERE = Path(__file__).parent
sys.path += [str(HERE.parent / "03_real_footage"), str(HERE.parent / "06_lightglue")]
Original = matcher.Matcher


def make(version: list[str], onboard, cache, remember: bool):
    if version[0] == "original":
        return Original(onboard, cache)
    from slim import SlimMatcher

    finest, _, student = version[1].partition(":")
    return SlimMatcher(onboard, cache, int(version[0]), int(finest), remember, student)


def photos(version: list[str]) -> dict:
    import matchers
    import run as real

    matcher.VIEW_M = real.VIEW_M
    ref, shots = real.reference(), real.photos()
    m, nav, rng = make(version, None, None, False), navigator.Navigator(np.zeros((1, 4)), (0, 0), 1.0), np.random.default_rng(0)

    def look(p, center):
        m.map = real.Map(ref, center)
        a, b, conf = m.match("", real.load_view(p, 0), real.attitude(p), p["h"], 0)
        cv2.setRNGSeed(0)
        fix = nav._solve(a, b, conf)
        best, _, agree = matchers.geometry(a[conf > 0.3], b[conf > 0.3])
        off = lambda q: None if q is None else float(np.hypot(*(q - p["xy"])))
        return off(None if fix is None else fix[0]), off(best), agree, int((conf > 0.3).sum())

    right, wrong = [], []
    for p in shots:
        right.append(look(p, p["xy"] + rng.uniform(-real.SEARCH_M, real.SEARCH_M, 2)))
        far, half = p["xy"], real.MAP_HALF_M - real.CROP_M / 2
        while np.hypot(*(far - p["xy"])) < real.CROP_M:
            far = rng.uniform(-half, half, 2)
        wrong.append(look(p, far))
    ok = [r[0] for r in right if r[0] is not None]
    return {"photos": len(shots), "located": len(ok), "median_m": round(float(np.median(ok)), 1) if ok else None,
            "worst_m": round(max(ok), 1) if ok else None, "wrong_accepted": sum(w[0] is not None for w in wrong),
            "rows": [[*r, *w] for r, w in zip(right, wrong, strict=True)],
            "best_guess_within_25m": sum(r[1] is not None and r[1] < 25 for r in right)}  # fmt: skip


def flight(seed: int, version: list[str]) -> dict:
    name = "_".join(version)
    if name != "original":
        import slim  # noqa: F401  before the matcher class is swapped below
    matcher.Matcher = lambda onboard, cache: make(
        version, onboard, cache if name == "original" else cache.parent / f"matches_slim_{name}", True
    )
    if "--late" in sys.argv:
        replay.LATENCY_S = float(sys.argv[sys.argv.index("--late") + 1])
        navigator.MATCH_EVERY_S = max(navigator.MATCH_EVERY_S, replay.LATENCY_S)
    if "--dice" in sys.argv:  # same flight, other random draws in the filter and the starting error
        dice, plain = int(sys.argv[sys.argv.index("--dice") + 1]), np.random.default_rng
        fixed = replay.scenario.make(seed)  # drawn before the change: the flight itself must stay the same
        replay.scenario.make = lambda _: fixed
        np.random.default_rng = lambda s=None: plain([s, dice]) if s == seed else plain(s)
    return {k: v for k, v in replay.replay(seed).items() if k != "new_matches"}


def main() -> None:
    what, version = sys.argv[1], [a for a in sys.argv[2:4] if not a.startswith("--")]
    if version[0] == "original":
        version = version[:1]
    out = photos(version) if what == "photos" else flight(int(what), version)
    late = sys.argv[sys.argv.index("--late") + 1] if "--late" in sys.argv else None
    dice = int(sys.argv[sys.argv.index("--dice") + 1]) if "--dice" in sys.argv else 0
    row = {"dice": dice, "test": "photos" if what == "photos" else "flight", "version": " ".join(version), "late_s": late, **out}
    (ROOT / "runs/slim").mkdir(exist_ok=True)
    (ROOT / f"runs/slim/{'_'.join(sys.argv[1:])}.json").write_text(json.dumps(row))
    print(json.dumps({k: v for k, v in row.items() if k != "rows"}))


if __name__ == "__main__":
    main()
