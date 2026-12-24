"""Locate real drone photos on a public aerial photo with the same matcher and acceptance rule.

Drone: Aukerman Park, Ohio, 2016-06-29, senseFly fixed wing, CC0 (OpenDroneMap).
Map: USGS National Map orthoimagery (public domain), a different camera and date.
Each photo's own GPS is the reference. It is ordinary GPS, so a few metres of error are its own.

python experiments/03_real_footage/run.py
"""

import io
import json
import re
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pyproj import CRS, Transformer

from visnav import camera, matcher, navigator
from visnav.area import ROOT

HERE = Path(__file__).parent
DATA = ROOT / "data/real/aukerman"
SENSOR_W_MM, FOCAL_MM = 6.17, 4.45  # Sony WX220
PHOTOS = "https://codeload.github.com/OpenDroneMap/odm_data_aukerman/zip/refs/heads/master"
SITE = (41.3040, -81.7520)
SERVER = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage?"
GROUND_M = 276.0  # USGS elevation of the site above sea level
GEOID_M = -33.7  # the photos store height above the GPS ellipsoid, which here is 34 m below sea level
MAP_HALF_M = 500
GSD = matcher.GSD
VIEW_M = 150.0  # the drone flew at about 100 m, so its photos cover less ground than in Astana
CROP_M = 300.0  # part of the map searched
SEARCH_M = 60.0  # the position guess is off by up to this much east and north


def download() -> None:
    """The drone photos, about 400 MB, from OpenDroneMap's public repository."""
    if (DATA / "images").exists():
        return
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as tmp:
        with urllib.request.urlopen(PHOTOS, timeout=120) as r:
            shutil.copyfileobj(r, tmp)
        with zipfile.ZipFile(tmp) as z:
            for name in z.namelist():
                parts = Path(name).parts[1:]  # drop the archive's own top folder
                if parts and not name.endswith("/") and (parts[0] == "images" or parts[0].startswith("license")):
                    file = DATA / parts[0] if len(parts) == 1 else DATA / "images.part" / parts[-1]
                    file.parent.mkdir(exist_ok=True)
                    file.write_bytes(z.read(name))
    (DATA / "images.part").rename(DATA / "images")


def tf():
    lat, lon = SITE
    crs = CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m")
    return crs, Transformer.from_crs(4326, crs, always_xy=True)


def aerial(box, size: int) -> np.ndarray:
    """One square of USGS orthoimagery; box in Web Mercator."""
    q = {"bbox": ",".join(map(str, box)), "bboxSR": 3857, "imageSR": 3857, "size": f"{size},{size}",
             "format": "png", "bandIds": "0,1,2", "f": "image"}  # fmt: skip
    req = urllib.request.Request(SERVER + urllib.parse.urlencode(q), headers={"User-Agent": "visnav/0.1"})
    for attempt in range(12):
        try:
            data = urllib.request.urlopen(req, timeout=180).read()
            return np.array(Image.open(io.BytesIO(data)).convert("RGB"))
        except (OSError, ValueError):
            if attempt == 11:
                raise
            time.sleep(30)


def reference() -> np.ndarray:
    """North-up aerial photo of the site in local metres, 0.25 m per pixel."""
    file = DATA / "map.png"
    if not file.exists():
        crs, _t = tf()
        n = round(2 * MAP_HALF_M / GSD)
        # The server only knows named projections: ask for Web Mercator, then resample.
        merc = Transformer.from_crs(crs, 3857, always_xy=True)
        e = MAP_HALF_M + 20
        xs, ys = merc.transform([-e, e, -e, e], [-e, -e, e, e])
        box = min(xs), min(ys), max(xs), max(ys)
        size = 4000
        half, wx, wy = size // 2, (box[2] - box[0]) / 2, (box[3] - box[1]) / 2
        src = np.zeros((size, size, 3), np.uint8)
        for r in range(2):
            for c in range(2):
                part = box[0] + c * wx, box[3] - (r + 1) * wy, box[0] + (c + 1) * wx, box[3] - r * wy
                src[r * half : (r + 1) * half, c * half : (c + 1) * half] = aerial(part, half)
        gx, gy = np.meshgrid((np.arange(n) + 0.5) * GSD - MAP_HALF_M, MAP_HALF_M - (np.arange(n) + 0.5) * GSD)
        mx, my = merc.transform(gx, gy)
        u = (mx - box[0]) / (box[2] - box[0]) * size - 0.5
        v = (box[3] - my) / (box[3] - box[1]) * size - 0.5
        out = cv2.remap(src, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
        cv2.imwrite(str(file), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return cv2.imread(str(file))


def photos() -> list[dict]:
    _, t = tf()
    out = []
    for f in sorted((DATA / "images").glob("*.JPG")):
        raw = f.read_bytes()
        gps = Image.open(io.BytesIO(raw))._getexif()[34853]
        deg = lambda v, r: float(v[0] + v[1] / 60 + v[2] / 3600) * (-1 if r in "SW" else 1)
        x, y = t.transform(deg(gps[4], gps[3]), deg(gps[2], gps[1]))
        a = {k.decode(): float(v) for k, v in re.findall(rb'(Yaw|Pitch|Roll)="?>?([-\d.]+)', raw)}
        out.append({"file": f, "xy": np.array([x, y]), "h": float(gps[6]) - GEOID_M - GROUND_M, **a})
    return out


def load_view(p: dict, turn: float):
    """Resample the photo to the simulated camera's image, so the shared code can be used as is."""
    img = cv2.imread(str(p["file"]), cv2.IMREAD_REDUCED_COLOR_2 | cv2.IMREAD_IGNORE_ORIENTATION)
    img = np.ascontiguousarray(np.rot90(img, round(turn / 90)))
    h, w = img.shape[:2]
    f = FOCAL_MM / SENSOR_W_MM * max(h, w)
    s = camera.FOCAL / f
    M = np.float32([[s, 0, camera.W / 2 - s * w / 2], [0, s, camera.H / 2 - s * h / 2]])
    return cv2.warpAffine(img, M, (camera.W, camera.H), flags=cv2.INTER_AREA)


def attitude(p: dict) -> np.ndarray:
    # Tags: yaw clockwise from north, pitch nose up, roll right wing down. Ours: east/north/up.
    return camera.euler((p["Roll"], -p["Pitch"], 90 - p["Yaw"]))


class Map:
    """One square of the aerial photo, in the form the matcher expects."""

    def __init__(self, ref: np.ndarray, center):
        half = CROP_M / 2
        c = round((center[0] - half + MAP_HALF_M) / GSD)
        r = round((MAP_HALF_M - center[1] - half) / GSD)
        n = round(CROP_M / GSD)
        c, r = np.clip([c, r], 0, ref.shape[0] - n)
        crop = ref[r : r + n, c : c + n].copy()
        self.crops = [(crop, np.ones((n, n), bool), c * GSD - MAP_HALF_M, MAP_HALF_M - r * GSD)]


def main() -> None:
    download()
    matcher.VIEW_M = VIEW_M
    ref, shots = reference(), photos()
    m = matcher.Matcher(None)
    nav = navigator.Navigator(np.zeros((1, 4)), (0, 0), 1.0)
    rng = np.random.default_rng(0)

    def locate(p, turn, center):
        m.map = Map(ref, center)
        a, b, conf = m.match("", load_view(p, turn), attitude(p), p["h"], 0)
        keep = conf > 0.3
        A, inl = cv2.estimateAffinePartial2D(a[keep], b[keep], method=cv2.RANSAC, ransacReprojThreshold=3.0) \
            if keep.sum() > 10 else (None, None)  # fmt: skip
        info = {"inliers": int(inl.sum()) if inl is not None else 0}
        if A is not None:
            info["scale"] = round(float(np.hypot(A[0, 0], A[1, 0])), 3)
            info["turn_deg"] = round(float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))), 1)
        fix = nav._solve(a, b, conf)
        return None if fix is None else fix[0], info

    # How the camera sits in the airframe is not documented: pick the quarter turn from 6 photos.
    probe = shots[:: len(shots) // 6][:6]
    # Only matches that come out upright count: the network also matches some upside-down photos.
    votes = {}
    for t in (0, 90, 180, 270):
        found = [locate(p, t, p["xy"])[1] for p in probe]
        votes[t] = sum(i["inliers"] for i in found if abs(i.get("turn_deg", 180)) < 45)
    turn = max(votes, key=votes.get)
    print("camera mounting, matches per quarter turn:", votes)

    rows = []
    for p in shots:
        guess = p["xy"] + rng.uniform(-SEARCH_M, SEARCH_M, 2)
        fix, info = locate(p, turn, guess)
        far = p["xy"]
        while np.hypot(*(far - p["xy"])) < CROP_M:  # no overlap with the true view
            far = rng.uniform(-MAP_HALF_M + CROP_M / 2, MAP_HALF_M - CROP_M / 2, 2)
        wrong, winfo = locate(p, turn, far)
        rows.append({
            "photo": p["file"].name, "height_m": round(p["h"], 1), "accepted": fix is not None, **info,
            "error_m": None if fix is None else round(float(np.hypot(*(fix - p["xy"]))), 1),
            "error_east_north_m": None if fix is None else [round(float(v), 1) for v in fix - p["xy"]],
            "wrong_place_accepted": wrong is not None, "wrong_place_inliers": winfo["inliers"],
        })  # fmt: skip
    (HERE / "results.json").write_text(json.dumps(rows, indent=1))
    ok = [r["error_m"] for r in rows if r["accepted"]]
    print(f"{len(ok)}/{len(rows)} photos located", end="")
    if ok:
        print(f", error median {np.median(ok):.1f} m, 90th percentile {np.percentile(ok, 90):.1f} m, max {max(ok):.1f} m")
    print(f"wrong place accepted: {sum(r['wrong_place_accepted'] for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
