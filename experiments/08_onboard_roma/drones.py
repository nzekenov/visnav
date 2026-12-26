"""Download real drone imagery from OpenAerialMap, and for places in the USA the public aerial photo of the same spot.

Each cut covers 315 m at 0.35 m per pixel, north up. NAME_0.jpg is the drone's picture; NAME_1.jpg is the USGS aerial
photo in the USA and the same drone picture elsewhere. US places are split: every fourth goes to data/drone_test and is
never trained on. Sources and licences (CC-BY and similar) are listed in sources.json. Usage: drones.py [most places]
"""

import json
import math
import random
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds

from visnav.area import ROOT

API = "https://api.openaerialmap.org/meta?"
USGS = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer/exportImage?"
TRAIN, TEST = ROOT / "data/fmow_train", ROOT / "data/drone_test"
GSD, PX = 0.35, 900
SIZE = GSD * PX
TEST_SITE = (41.304, -81.752)  # Aukerman Park, experiment 03: nothing within 30 km may be used
ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_TIMEOUT": "40", "GDAL_HTTP_MAX_RETRY": "2",
       "GDAL_HTTP_USERAGENT": "visnav/0.1", "CPL_VSIL_CURL_USE_HEAD": "NO",
       "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES", "GDAL_HTTP_MULTIPLEX": "YES"}  # fmt: skip


def get(url: str, timeout: float = 60) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "visnav/0.1"}), timeout=timeout) as r:
        return r.read()


def catalogue() -> list[dict]:
    def page(n):
        q = {"limit": 100, "page": n, "gsd_to": 0.2, "platform": "uav"}
        for _ in range(3):
            try:
                return json.loads(get(API + urllib.parse.urlencode(q)))["results"]
            except (OSError, ValueError):
                pass
        return []

    with ThreadPoolExecutor(8) as pool:
        rows = [m for p in pool.map(page, range(1, 109)) for m in p]
    out = {}
    for m in rows:
        b, lic = m.get("bbox"), (m.get("properties") or {}).get("license") or ""
        if not b or not lic.startswith("CC"):
            continue
        lat, lon = (b[1] + b[3]) / 2, (b[0] + b[2]) / 2
        w, h = (b[2] - b[0]) * 111320 * math.cos(math.radians(lat)), (b[3] - b[1]) * 110574
        near_test = math.hypot((lat - TEST_SITE[0]) * 111, (lon - TEST_SITE[1]) * 83) < 30
        kazakh = 46 < lon < 88 and 40.5 < lat < 55.5
        if min(w, h) < SIZE * 1.05 or max(w, h) > 30_000 or near_test or kazakh:
            continue
        usa = -125 < lon < -67 and 25 < lat < 49
        cell = round(lat * 40), round(lon * 40)  # one survey per 2-3 km, so that places do not repeat
        out.setdefault(cell, {"id": m["_id"], "url": m["uuid"], "bbox": b, "usa": usa, "licence": lic,
                              "provider": m.get("provider"), "title": m.get("title")})  # fmt: skip
    return list(out.values())


def box(lat: float, lon: float):
    """The cut in Web Mercator, whose metres are stretched by 1/cos(latitude)."""
    x = math.radians(lon) * 6378137
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * 6378137
    r = SIZE / 2 / math.cos(math.radians(lat))
    return x - r, y - r, x + r, y + r


def usgs(b) -> np.ndarray:
    q = {"bbox": ",".join(map(str, b)), "bboxSR": 3857, "imageSR": 3857, "size": f"{PX},{PX}", "format": "png",
         "bandIds": "0,1,2", "f": "image"}  # fmt: skip
    return cv2.imdecode(np.frombuffer(get(USGS + urllib.parse.urlencode(q), 90), np.uint8), cv2.IMREAD_COLOR)


def read(src, cut):
    """The cut and where it has data, from the file's own reduced copies, so little is downloaded."""
    window = src.window(*transform_bounds("EPSG:3857", src.crs, *cut))
    if window.col_off < 0 or window.row_off < 0 or window.col_off + window.width > src.width \
            or window.row_off + window.height > src.height:  # fmt: skip
        return np.zeros((3, PX, PX), np.uint8), np.zeros((PX, PX), np.uint8)
    # A touch finer than needed, then resampled to the exact square in memory.
    size = [max(1, round(v)) for v in (window.height, window.width)]
    f = max(1.0, min(size) / (1.3 * PX))
    shape = round(size[0] / f), round(size[1] / f)
    raw = src.read([1, 2, 3], window=window, out_shape=(3, *shape), resampling=Resampling.average)
    here = src.window_transform(window) * Affine.scale(size[1] / shape[1], size[0] / shape[0])
    img = np.zeros((4, PX, PX), np.uint8)
    full = np.concatenate([raw, (raw.max(0, keepdims=True) > 0).astype(np.uint8) * 255])
    reproject(full, img, src_transform=here, src_crs=src.crs, dst_transform=from_bounds(*cut, PX, PX),
              dst_crs="EPSG:3857", resampling=Resampling.bilinear)  # fmt: skip
    return img[:3], img[3]


def take(m: dict) -> str | None:
    test = m["usa"] and int(m["id"], 16) % 4 == 0
    out = TEST if test else TRAIN
    name = f"oam{'us' if m['usa'] else ''}_{m['id']}"
    if (out / f"{name}_1.jpg").exists():
        return name
    rng = random.Random(m["id"])
    b = m["bbox"]
    with rasterio.Env(**ENV), rasterio.open(m["url"]) as src:
        if src.count < 3 or src.dtypes[0] != "uint8":
            return None
        for _ in range(4):  # surveys have ragged edges: look for a full square, middle first
            s = 0.5 if _ == 0 else rng.uniform(0.25, 0.75)
            t = 0.5 if _ == 0 else rng.uniform(0.25, 0.75)
            cut = box(b[1] + (b[3] - b[1]) * t, b[0] + (b[2] - b[0]) * s)
            img, mask = read(src, cut)
            if (mask > 0).mean() > 0.985 and (img.max(0) > 5).mean() > 0.97 and img.std() > 12:
                break
        else:
            return None
    drone = cv2.cvtColor(img.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)
    ref = drone
    if m["usa"]:
        ref = usgs(cut)
        if ref is None or ref.std() < 8:
            return None
    cv2.imwrite(str(out / f"{name}_0.jpg"), drone, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(str(out / f"{name}_1.jpg"), ref, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return name


def main() -> None:
    TEST.mkdir(parents=True, exist_ok=True)
    most = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
    rows = catalogue()
    random.Random(0).shuffle(rows)
    rows.sort(key=lambda m: not m["usa"])  # the American ones first: they come as real pairs
    print(len(rows), "surveys,", sum(m["usa"] for m in rows), "in the USA", flush=True)
    sources, errors = [], 0
    with ThreadPoolExecutor(20) as pool:
        jobs = {pool.submit(take, m): m for m in rows[:most]}
        for n, j in enumerate(as_completed(jobs)):
            try:
                name = j.result()
            except Exception as e:  # noqa: BLE001  a broken upload must not stop the rest
                errors += 1
                if errors < 4:
                    print("skipped:", repr(e)[:150], flush=True)
                continue
            if name:
                sources.append({"file": name, **{k: jobs[j][k] for k in ("url", "licence", "provider", "title")}})
            if n % 100 == 0:
                print(n, "tried,", len(sources), "kept,", errors, "errors", flush=True)
                (TEST / "sources.json").write_text(json.dumps(sources, indent=1))
    (TEST / "sources.json").write_text(json.dumps(sources, indent=1))
    print("finished:", len(sources), "kept,", errors, "errors;", len(list(TEST.glob("*_0.jpg"))), "test pairs")


if __name__ == "__main__":
    main()
