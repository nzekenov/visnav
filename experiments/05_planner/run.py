"""Fly each planner case both ways: straight to the goal, and through photo patches.

GPS is cut at the start point. The flight ends when the drone believes it is at the goal; its true
distance from the goal at that moment is the result.

python experiments/05_planner/run.py fly       # resumable, two flights at a time
python experiments/05_planner/run.py judge     # writes results.json
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
from cases import cases

from visnav.area import ASTANA, ROOT

HERE = Path(__file__).parent
KINDS = ("direct", "patches")


def done(name: str) -> bool:
    file = ROOT / "runs" / name / "flight.json"
    return file.exists() and "imu_coverage" in json.loads(file.read_text())


def fly() -> None:
    slots: Queue = Queue()
    for i in (1, 2):
        slots.put(i)

    def one(job):
        c, kind = job
        name = f"plan_{kind}_{c['case']}"
        if done(name):
            return
        i = slots.get()
        points = ";".join(f"{x:.1f},{y:.1f}" for x, y in c[kind])
        with (ROOT / f"runs/{name}.log").open("w") as log:
            subprocess.run(
                [sys.executable, "-m", "visnav.fly", "--name", name, "--seed", str(200 + c["case"]),
                 f"--points={points}", "--navigator", "map", "--instance", str(i)],
                stdout=log, stderr=subprocess.STDOUT, timeout=1200, check=False)  # fmt: skip
        for f in (ROOT / "runs" / name / "frames").glob("*.jpg"):  # 0.6 GB per flight
            f.unlink()
        subprocess.run(["gzip", "-f", ROOT / "runs" / name / "px4.ulg"], check=False)
        slots.put(i)
        print(name, "finished", flush=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, [(c, k) for c in cases() for k in KINDS]))


def judge() -> None:
    rows = []
    for c in cases():
        row = {k: v for k, v in c.items() if k not in KINDS}
        for kind in KINDS:
            run = ROOT / "runs" / f"plan_{kind}_{c['case']}"
            meta = json.loads((run / "flight.json").read_text())
            true = np.loadtxt(run / "poses.csv", delimiter=",", skiprows=1)[:, :4]
            track = np.array(meta["track"])
            track = track[np.unique(track[:, 3], return_index=True)[1]]
            est = np.column_stack(ASTANA.to_local(track[:, 0], track[:, 1]))
            cut = next(e["t"] for e in meta["events"] if e["kind"] == "gps_cut")
            t = track[:, 3]
            k = (t >= cut) & (t <= true[-1, 0])
            at = np.column_stack([np.interp(t[k], true[:, 0], true[:, i]) for i in (1, 2)])
            err = np.hypot(*(est[k] - at).T)
            ok = meta["outcome"] == "reached goal"
            m = np.load(run / "navigator.npz")["matches"]
            row[kind] = {
                "outcome": meta["outcome"], "valid": meta["imu_coverage"] >= 0.995,
                "from_goal_m": round(float(np.hypot(*(at[-1] - c[kind][-1]))), 1) if ok else None,
                "error_at_goal_m": round(float(err[-1]), 1), "error_max_m": round(float(err.max()), 1),
                "error_median_m": round(float(np.median(err)), 1),
                "km": round(float(np.hypot(*np.diff(at, axis=0).T).sum() / 1000), 2),
                "seconds": round(float(t[k][-1] - cut)), "fixes": int(m[:, 2].sum()) if len(m) else 0,
            }  # fmt: skip
        rows.append(row)
        print(json.dumps(row))
    (HERE / "results.json").write_text(json.dumps(rows, indent=1))
    for kind in KINDS:
        for key in ("error_max_m", "error_at_goal_m", "km"):
            v = [r[kind][key] for r in rows]
            print(f"{kind} {key}: mean {np.mean(v):.2f}, worst {max(v):.2f}")


if __name__ == "__main__":
    {"fly": fly, "judge": judge}[sys.argv[1]]()
