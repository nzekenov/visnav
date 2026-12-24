"""Score the navigator on recorded flights. Fixed: the autoresearch loop must not edit this file.

GPS is taken away at the scenario's cut point; from there to landing the navigator only gets what a
drone would have. Score = mean over flights of the 95th percentile position error, in metres.

python -m visnav.replay            development flights
python -m visnav.replay --no-map   odometry only
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import cv2
import numpy as np

from visnav import camera, matcher, navigator, scenario
from visnav.area import ROOT
from visnav.fly import MIN_IMU_COVERAGE

LATENCY_S = 0.6  # a map fix arrives this long after its photo


def load(seed: int):
    run = ROOT / "runs" / f"rec_{seed:03d}"
    sc = scenario.make(seed)
    meta = json.loads((run / "flight.json").read_text())
    if meta["outcome"] != "landed":
        raise RuntimeError(f"recording {seed} is incomplete: {meta['outcome']}")
    if meta["imu_coverage"] < MIN_IMU_COVERAGE:
        raise RuntimeError(f"recording {seed} lost motion samples: {meta['imu_coverage']:.4f}")
    pose = np.loadtxt(run / "poses.csv", delimiter=",", skiprows=1)
    tel = np.load(run / "telemetry.npz")
    cut = next(e["t"] for e in meta["events"] if e["kind"] == "reached" and e["value"] >= sc.cut_after)
    files = [f for f in sorted((run / "frames").glob("*.jpg")) if int(f.stem) / 1000 >= cut]
    end = pose[(pose[:, 3] > 2), 0].max()
    files = [f for f in files if int(f.stem) / 1000 <= end]
    cache = run / "gray.npy"
    if not cache.exists():
        def small(f):
            img = sc.degrade(cv2.imread(str(f)), int(f.stem) / 1000)
            return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

        np.save(cache, np.stack([small(f) for f in files]))
    return run, sc, pose, tel["attitude"], tel["height"], files, np.load(cache, mmap_mode="r")


def replay(seed: int, use_map: bool = True) -> dict:
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    run, sc, pose, att, hgt, files, grays = load(seed)
    onboard = matcher.OnboardMap()
    mt = matcher.Matcher(onboard, run / "matches")
    mount = camera.euler(sc.mount_deg)
    t0 = int(files[0].stem) / 1000
    true = lambda t: np.array([np.interp(t, pose[:, 0], pose[:, k]) for k in (1, 2)])
    rng = np.random.default_rng(seed)
    nav = navigator.Navigator(onboard.patches, true(t0) + rng.normal(0, 1.2, 2), 1.5, seed)
    pending, rows, matched = [], [], 0
    for f, gray in zip(files, grays, strict=True):
        t = int(f.stem) / 1000
        k = min(np.searchsorted(att[:, 0], t), len(att) - 1)
        # The navigator assumes a perfectly mounted camera, so its attitude is off by the mount error.
        R = camera.px4_rotation(att[k, 1:5]) @ mount.T
        h = float(np.interp(t, hgt[:, 0], hgt[:, 1])) * sc.height_scale
        nav.on_frame(t, np.asarray(gray), R, max(h, 0.1))
        while pending and pending[0][0] <= t:
            _, job, result = pending.pop(0)
            matched += nav.on_match(job, *result)
        job = nav.next_job(t, h, matcher.VIEW_M) if use_map else None
        if job:
            def image(f=f, t=t):
                return sc.degrade(cv2.imread(str(f)), t)

            cached = mt.cache / f"{f.stem}_{job.patch}.npz"
            img = None if cached.exists() else image()
            pending.append((t + LATENCY_S, job, mt.match(f.stem, img, R, h, job.patch)))
        rows.append((t, *nav.position, nav.std, *true(t)))
    r = np.array(rows)
    err = np.hypot(r[:, 1] - r[:, 4], r[:, 2] - r[:, 5])
    np.save(run / ("replay.npy" if use_map else "replay_nomap.npy"), r)
    return {
        "seed": seed, "p95": float(np.percentile(err, 95)), "median": float(np.median(err)),
        "max": float(err.max()), "end": float(err[-1]), "fixes": matched,
        "calibration": float(np.mean(err < 3 * r[:, 3])), "new_matches": mt.computed,
        "km": float(np.hypot(*np.diff(r[:, 4:6], axis=0).T).sum() / 1000),
    }  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--no-map", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs="*", default=list(scenario.DEV_SEEDS))
    a = p.parse_args()
    start = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        out = list(pool.map(replay, a.seeds, [not a.no_map] * len(a.seeds)))
    for r in out:
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}))
    print(f"score: {np.mean([r['p95'] for r in out]):.3f}")
    print(f"worst: {max(r['max'] for r in out):.3f}")
    print(f"seconds: {time.time() - start:.1f}")


if __name__ == "__main__":
    main()
