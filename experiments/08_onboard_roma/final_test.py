"""The final test: real drone flights over China (UAV-VisLoc v3, flights 05, 06 and 10) that nothing was tuned on.

Rules, fixed on 2026-12-26 before any network saw these photos:
- All photos of the three flights count. No setting, threshold or network may be changed after looking at the result.
- The map is a 315 m square whose middle is up to 55 m off in each direction, as in drone_test.py.
- "Located" is accepted by the project's unchanged rule and within 50 m. The limit is wider than the usual 25 m because
  the truth is poor: GPS gives the drone's position, not the spot the tilted camera looks at. That is corrected with the
  recorded tilt, and neighbouring photos then still disagree by about 10 to 15 m. The count within 25 m is given too.
- Every photo is also shown a map from at least 400 m away. Any accepted answer there is false.
- Photo scale and tilt correction come from SIFT between neighbouring photos and GPS (links files), not from the map or
  a network. All versions get the same pictures.

Usage: final_test.py original | SIDE FINEST[:STUDENT] | lightglue NAME. Or: final_test.py show
"""

import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from visnav.area import ROOT

FLIGHTS = ("05", "06", "10")
ZIPS = Path.home() / "Downloads"
GSD, MAP_M, VIEW_M, SHIFT_M, FAR_M = 0.25, 315.0, 150.0, 55.0, 400.0


class Flight:
    def __init__(self, k: str):
        self.z = zipfile.ZipFile(ZIPS / f"{k}.zip")
        self.files = {Path(n).name: n for n in self.z.namelist()}
        photos, tiles = (list(csv.DictReader(io.StringIO(self.z.read(f"{k}/{k}-{w}-coordinates.csv").decode("utf-8-sig"))))
                         for w in ("UAV", "satellite-tile"))  # fmt: skip
        self.names = [p["filename"] for p in photos]
        col = lambda n: np.array([float(p[n]) for p in photos])
        lat, lon = col("lat"), col("lon")
        self.my, self.mx = 111132.0, 111320 * np.cos(np.radians(lat.mean()))
        z = lon * self.mx + 1j * lat * self.my
        # Fit: photo offset * half width = GPS step + change of the tilt offset.
        d = np.load(ROOT / f"data/visloc/{k}_links.npz")
        i, p = d["I"], d["P"]
        w = np.tan(np.radians(col("roll"))) + 1j * np.tan(np.radians(col("pitch")))
        e = np.exp(-1j * np.radians(col("Phi1")))
        tilt = np.c_[w * e, np.conj(w) * e]
        c, q, keep = np.c_[p, tilt[i] - tilt[i + 1]], z[i + 1] - z[i], np.ones(len(i), bool)
        for _ in range(8):
            x = np.linalg.lstsq(c[keep], q[keep], rcond=None)[0]
            r = np.abs(q - c @ x)
            keep = r < max(3 * np.median(r), 5)
        self.center = z + tilt @ x[1:]
        # The ground rises and falls: half width from the links nearby.
        local = np.abs(np.diff(self.center)[i]) / np.maximum(np.abs(p), 1e-6)
        good = np.abs(p) > 0.2
        near = [np.argsort(np.where(good, np.abs(i - n), 10**6))[:15] for n in range(len(z))]
        self.half = np.array([np.median(local[n]) for n in near])
        rc = np.array([[int(v) for v in re.findall(r"\d+", t["patchname"])[-2:]] for t in tiles])
        self.lat = np.polyfit(rc[:, 0], [float(t["latitude"]) for t in tiles], 1)
        self.lon = np.polyfit(rc[:, 1], [float(t["longitude"]) for t in tiles], 1)
        size = self.read(f"satellite{k}_{tiles[0]['patchname']}").shape[0]
        self.lat[1] -= self.lat[0] * (size - 1) / 2  # the listed position is the middle of the tile
        self.lon[1] -= self.lon[0] * (size - 1) / 2
        self.map = np.zeros((*(rc.max(0) + size), 3), np.uint8)
        for (r, c), t in zip(rc, tiles, strict=True):
            self.map[r : r + size, c : c + size] = self.read(f"satellite{k}_{t['patchname']}")

    def read(self, name):
        return cv2.imdecode(np.frombuffer(self.z.read(self.files[name]), np.uint8), 1)

    def crop(self, at: complex, side=MAP_M):
        n = round(side / GSD)
        col = (at.real / self.mx - self.lon[1]) / self.lon[0]
        row = (at.imag / self.my - self.lat[1]) / self.lat[0]
        sx, sy = GSD / self.mx / self.lon[0], -GSD / self.my / self.lat[0]
        M = np.array([[sx, 0, col - sx * (n - 1) / 2], [0, sy, row - sy * (n - 1) / 2]])
        return cv2.warpAffine(self.map, M, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def view(self, j: int):
        img, n = self.read(self.names[j]), round(VIEW_M / GSD)
        k = 2 * self.half[j] / img.shape[0] / GSD  # output pixels per photo pixel
        if k < 1:
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            k = 1.0
        M = np.array([[k, 0, n / 2 - k * img.shape[1] / 2], [0, k, n / 2 - k * img.shape[0] / 2]])
        return cv2.warpAffine(img, M, (n, n), flags=cv2.INTER_LINEAR)


def show() -> None:
    rows = []
    for k in FLIGHTS:
        f = Flight(k)
        print(k, len(f.names), "photos, half width m", np.percentile(f.half, [5, 50, 95]).round(), "map", f.map.shape,
              "tilt offset m", np.percentile(np.abs(f.center - f.center.mean()), [100]).round())  # fmt: skip
        for j in np.linspace(5, len(f.names) - 6, 6).astype(int):
            rows.append(np.vstack([cv2.resize(f.view(j), (260, 260)), cv2.resize(f.crop(f.center[j], VIEW_M), (260, 260))]))
    out = np.vstack([np.hstack(rows[i : i + 6]) for i in range(0, len(rows), 6)])
    cv2.imwrite(sys.argv[2], out)


def main() -> None:
    from check import make
    from drone_test import solve

    from visnav import navigator

    version = sys.argv[1:]
    if version[0] == "lightglue":
        import matchers

        m = matchers.make(version[1])
    else:
        m = make(version, None, None, False)
    nav, rows = navigator.Navigator(np.zeros((1, 4)), (0, 0), 1.0), []
    for k in FLIGHTS:
        f, rng = Flight(k), np.random.default_rng(int(k))
        for j, at in enumerate(f.center):
            shift = complex(*rng.uniform(-SHIFT_M, SHIFT_M, 2))  # where the photo is, seen from the middle of the map
            other = f.center[rng.choice(np.flatnonzero(np.abs(f.center - at) > FAR_M))]
            view = f.view(j)
            fix, best, agree, n = solve(nav, m, view, f.crop(at - shift))
            false = solve(nav, m, view, f.crop(other))
            off = lambda q, s=shift: None if q is None else round(float(abs(complex(*q) - s)), 1)
            rows.append({"flight": k, "photo": f.names[j], "error_m": off(fix), "best_guess_m": off(best), "agree": agree,
                         "n": n, "wrong_accepted": false[0] is not None})  # fmt: skip
    out = {"version": " ".join(version)}
    for k in (*FLIGHTS, "all"):
        r = [r for r in rows if k in (r["flight"], "all")]
        e = np.array([x["error_m"] for x in r if x["error_m"] is not None])
        out[k] = {"photos": len(r), "located_50m": int((e < 50).sum()), "within_25m": int((e < 25).sum()),
                  "accepted_but_far": int((e >= 50).sum()), "median_m": round(float(np.median(e)), 1) if len(e) else None,
                  "wrong_map_accepted": sum(x["wrong_accepted"] for x in r)}  # fmt: skip
    (ROOT / "runs/slim").mkdir(exist_ok=True)
    (ROOT / f"runs/slim/final_{'_'.join(version)}.json").write_text(json.dumps({"test": "final", **out, "rows": rows}))
    print(json.dumps(out))


if __name__ == "__main__":
    show() if sys.argv[1] == "show" else main()
