"""Judge flights in which GPS was lost, against the simulator's true position.

A flight succeeds if, after losing GPS, it
  - passes every remaining stop of its route, with position error under 25 m there, and
  - lands within 25 m of home.

python -m visnav.evaluate runs/live_map_*        prints a table and writes docs/results.json with --save
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from visnav.area import ASTANA, ROOT, Area
from visnav.fly import MIN_IMU_COVERAGE

LIMIT_M = 25.0
PASS_M = 30.0  # PX4 turns towards the next stop 15 m before reaching one


def judge(true: np.ndarray, est: np.ndarray, stops: np.ndarray, cut: float) -> dict:
    """true: t, x, y, z rows; est: t, x, y rows (what PX4 believed); stops: x, y after the cut."""
    est = est[(est[:, 0] >= cut) & (est[:, 0] <= true[-1, 0])]
    at = np.column_stack([np.interp(est[:, 0], true[:, 0], true[:, k]) for k in (1, 2, 3)])
    err = np.hypot(*(est[:, 1:3] - at[:, :2]).T)
    flying = at[:, 2] > 2
    first, stop_errors, missed = 0, [], 0
    for s in stops:  # in route order
        d = np.hypot(*(est[first:, 1:3] - s).T)
        near = np.flatnonzero(d < PASS_M)
        if not len(near):
            missed += 1
            continue
        # Closest approach within the first pass over this stop.
        k = near[0]
        while k + 1 < len(d) and d[k + 1] <= d[k]:
            k += 1
        first += int(k)
        stop_errors.append(float(err[first]))
    home = float(np.hypot(*true[-1, 1:3]))
    return {
        "stops": len(stops), "missed": missed, "stop_errors_m": [round(e, 1) for e in stop_errors],
        "landed_from_home_m": round(home, 1),
        "error_median_m": round(float(np.median(err[flying])), 1),
        "error_p95_m": round(float(np.percentile(err[flying], 95)), 1),
        "error_max_m": round(float(err[flying].max()), 1),
        "seconds_without_gps": round(float(est[flying][-1, 0] - cut)),
        "km_without_gps": round(float(np.hypot(*np.diff(at[flying][:, :2], axis=0).T).sum() / 1000), 2),
        "success": bool(not missed and max(stop_errors, default=0) < LIMIT_M and home < LIMIT_M),
    }  # fmt: skip


def evaluate(run: Path, area: Area = ASTANA) -> dict:
    meta = json.loads((run / "flight.json").read_text())
    out = {"run": run.name, "navigator": meta.get("navigator"), "outcome": meta["outcome"],
           "imu_coverage": round(meta.get("imu_coverage", 0), 4)}  # fmt: skip
    out["valid"] = out["imu_coverage"] >= MIN_IMU_COVERAGE
    true = np.loadtxt(run / "poses.csv", delimiter=",", skiprows=1)[:, :4]
    track = np.array(meta["track"])
    track = track[np.unique(track[:, 3], return_index=True)[1]]
    est = np.column_stack([track[:, 3], *area.to_local(track[:, 0], track[:, 1])])
    cut = next(e["t"] for e in meta["events"] if e["kind"] == "gps_cut")
    centers = {p.site: p.center for p in area.patches(area.map_date)}
    route = meta["scenario"]["route"]
    after = next(e["value"] for e in meta["events"] if e["kind"] == "reached" and e["value"] >= meta["cut_after"])
    out.update(judge(true, est, np.array([centers[s] for s in route[after:]]).reshape(-1, 2), cut))
    if meta["outcome"] != "landed":
        out["success"] = False
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a success rate."""
    p, d = k / n, 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    rows = [evaluate(r) for r in a.runs]
    for r in rows:
        print(json.dumps(r))
    for nav in sorted({str(r["navigator"]) for r in rows}):
        mine = [r for r in rows if str(r["navigator"]) == nav]
        k = sum(r["success"] for r in mine)
        lo, hi = wilson(k, len(mine))
        bad = sum(not r["valid"] for r in mine)
        print(f"{nav}: {k}/{len(mine)} succeeded, 95% interval {lo:.0%}-{hi:.0%}, invalid flights: {bad}")
    if a.save:
        (ROOT / a.save).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
