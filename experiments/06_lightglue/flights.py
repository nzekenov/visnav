"""Replay a recorded flight with another matcher. Usage: flights.py MATCHER SEED [MIN_POINTS]"""

import json
import sys

import matchers

from visnav import matcher, navigator, replay

Original = matcher.Matcher


def main() -> None:
    name, seed = sys.argv[1], int(sys.argv[2])
    if len(sys.argv) > 3:
        navigator.FIX_INLIERS = int(sys.argv[3])

    def make(onboard, cache):
        if name == "roma":
            return Original(onboard, cache)
        return matchers.LightGlueMatcher(onboard, name, cache.parent / f"matches_{name}")

    matcher.Matcher = make
    print(json.dumps({"matcher": name, "min_points": navigator.FIX_INLIERS, **replay.replay(seed)}))


if __name__ == "__main__":
    main()
