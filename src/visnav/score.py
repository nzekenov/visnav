"""Compare where the drone really was with where PX4 believed it was.

python -m visnav.score with_gps gps_cut
"""

import json
import sys

import numpy as np

from visnav.area import ASTANA, ROOT, Area


def score(area: Area, name: str) -> dict:
    run = ROOT / "runs" / name
    meta = json.loads((run / "flight.json").read_text())
    true = np.loadtxt(run / "poses.csv", delimiter=",", skiprows=1)
    est = np.array(meta["track"])
    est = est[np.unique(est[:, 3], return_index=True)[1]]
    x, y = area.to_local(est[:, 0], est[:, 1])
    t = est[:, 3]
    ok = (t >= true[0, 0]) & (t <= true[-1, 0])
    tx, ty, tz = (np.interp(t, true[:, 0], true[:, k]) for k in (1, 2, 3))
    err = np.hypot(x - tx, y - ty)
    flying = ok & (tz > 2)
    cut = next((e["t"] for e in meta["events"] if e["kind"] == "gps_cut"), None)
    out = {"outcome": meta["outcome"], "distance_m": float(np.hypot(np.diff(tx[ok]), np.diff(ty[ok])).sum())}
    before = flying & (t < cut) if cut else flying
    out["error_with_gps_median_m"] = float(np.median(err[before]))
    out["error_with_gps_max_m"] = float(err[before].max())
    if cut:
        after = flying & (t >= cut)
        out["seconds_in_air_after_cut"] = float(t[after][-1] - cut)
        out["error_at_touchdown_m"] = float(err[after][-1])
        out["moved_after_cut_m"] = float(np.hypot(tx[after][-1] - tx[after][0], ty[after][-1] - ty[after][0]))
    out["landed_from_home_m"] = float(np.hypot(true[-1, 1], true[-1, 2]))
    out["lowest_m"] = float(true[:, 3].min())
    return out


if __name__ == "__main__":
    for run_name in sys.argv[1:]:
        print(run_name)
        for k, v in score(ASTANA, run_name).items():
            print(f"  {k}: {v if isinstance(v, str) else round(v, 2)}")
