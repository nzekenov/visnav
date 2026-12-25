"""Experiment 03 (real drone photos) again, one matcher at a time. Usage: photos.py MATCHER [SHRINK]"""

import json
import sys
from pathlib import Path

import cv2
import matchers
import numpy as np

from visnav import matcher, navigator

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "03_real_footage"))
import run as real


def main() -> None:
    name = sys.argv[1]
    matchers.SHRINK = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    real.download()
    matcher.VIEW_M = real.VIEW_M
    ref, shots = real.reference(), real.photos()
    m = matchers.make(name)
    nav = navigator.Navigator(np.zeros((1, 4)), (0, 0), 1.0)
    rng = np.random.default_rng(0)  # same position guesses as experiment 03

    def locate(p, turn, center):
        m.map = real.Map(ref, center)
        a, b, conf = m.match("", real.load_view(p, turn), real.attitude(p), p["h"], 0)
        cv2.setRNGSeed(0)
        fix = nav._solve(a, b, conf)
        return None if fix is None else fix[0], *matchers.geometry(a, b)

    probe = shots[:: len(shots) // 6][:6]
    votes = {t: sum(locate(p, t, p["xy"])[2] for p in probe) for t in (0, 90, 180, 270)}
    turn = max(votes, key=votes.get)
    print(name, "agreeing points per camera mounting:", votes)
    rows = []
    for p in shots:
        guess = p["xy"] + rng.uniform(-real.SEARCH_M, real.SEARCH_M, 2)
        fix, raw, n, plain = locate(p, turn, guess)
        far = p["xy"]
        while np.hypot(*(far - p["xy"])) < real.CROP_M:
            half = real.MAP_HALF_M - real.CROP_M / 2
            far = rng.uniform(-half, half, 2)
        wfix, _, wn, wplain = locate(p, turn, far)
        err = lambda f, p=p: None if f is None else round(float(np.hypot(*(f - p["xy"]))), 1)
        rows.append({"photo": p["file"].name, "rule_error_m": err(fix), "points": n, "error_m": err(raw),
                     "wrong_rule": wfix is not None, "wrong_points": wn,
                     "plain_points": plain, "wrong_plain_points": wplain})  # fmt: skip
    (HERE / f"photos_{name}{'_' + sys.argv[2] if len(sys.argv) > 2 else ''}.json").write_text(
        json.dumps({"turn": turn, "rows": rows}, indent=1)
    )


if __name__ == "__main__":
    main()
