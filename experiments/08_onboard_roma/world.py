"""Build the multi-country test: unseen drone surveys (OpenAerialMap) with each country's own open aerial photo as map.

Rules, fixed on 2026-12-27 before any network saw these pictures:
- Every survey in the listed countries at least 190 m wide, not used in training, and more than 2 km from every survey that was.
  One survey per 0.025 degree cell. The drone's picture is the first full 180 m square found, middle first, in 8 tries.
  (First draft: a full 315 m square. Changed before any matching, because it left 18 places and only 150 m are used.)
- The map is 315 m wide and its middle is up to 55 m off in each direction.
- A pair is dropped only when a download fails, a picture is empty, or the survey has no full square. Never after matching.
- The USA is a random 150 of its surveys (seed 0), since it has far more than the rest and was a training country.
- France is tested twice, on the current map and on the 2006-2010 one.
- Same task, thresholds and versions as drone_test.py: located means accepted and within 25 m; within 50 m is given too.
- The fMoW training places have no published coordinates here, so an overlap with those cannot be fully excluded.
Usage: world.py list | world.py COUNTRY
"""

import csv
import json
import math
import random
import sys
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
from drones import API, ENV, PX, get, read, usgs

from visnav.area import ROOT

OUT = ROOT / "data/world_test"
VIEW_M, MAP_M, SHIFT_M = 180.0, 315.0, 55.0
# Name: search boxes, services (address, layer) tried in turn, credit
MAPS = {
    "netherlands": (["3.3,50.75,7.2,53.6"], [("https://service.pdok.nl/hwh/luchtfotorgb/wms/v1_0", "Actueel_orthoHR")], "PDOK, CC BY 4.0"),
    "spain": (["-9.3,36,3.3,43.8"], [("https://www.ign.es/wms-inspire/pnoa-ma", "OI.OrthoimageCoverage")], "PNOA, CC BY 4.0 scne.es"),
    "switzerland": (["5.9,45.8,10.5,47.8"], [("https://wms.geo.admin.ch/", "ch.swisstopo.swissimage")], "swisstopo"),
    "germany": (["5.9,47.3,15,55"], [
        ("https://geoservices.bayern.de/od/wms/dop/v1/dop20", "by_dop20c"),
        ("https://owsproxy.lgl-bw.de/owsproxy/ows/WMS_LGL-BW_ATKIS_DOP_20_C", "IMAGES_DOP_20_RGB"),
        ("https://www.gds-srv.hessen.de/cgi-bin/lika-services/ogc-free-images.ows", "he_dop20_rgb"),
        ("https://opendata.lgln.niedersachsen.de/doorman/noauth/dop_wms", "ni_dop20"),
        ("https://geodienste.sachsen.de/wms_geosn_dop-rgb/guest", "sn_dop_020"),
        ("https://isk.geobasis-bb.de/mapproxy/dop20c/service/wms", "bebb_dop20c"),
    ], "the states' survey offices: Bavaria, Lower Saxony CC BY 4.0; Baden-Wuerttemberg, Berlin/Brandenburg, Saxony dl-de/by-2-0; Hesse"),
    "czechia": (["12.1,48.6,18.8,51"], [("https://ags.cuzk.gov.cz/arcgis1/services/ORTOFOTO/MapServer/WMSServer", "0")], "CUZK, CC BY 4.0"),
    "slovenia": (["13.4,45.4,16.6,46.9"], [("https://ipi.eprostor.gov.si/wms-si-gurs-dts/wms", "SI.GURS.ZPDZ:DOF025_3857")], "GURS, CC BY 4.0"),
    "flanders": (["2.5,50.68,5.9,51.5"], [("https://geo.api.vlaanderen.be/OMWRGBMRVL/wms", "Ortho")], "Digitaal Vlaanderen"),
    "estonia": (["21.7,57.5,28.2,59.7"], [("https://kaart.maaamet.ee/wms/fotokaart", "EESTIFOTO")], "Maa-amet"),
    "france": (["-5,42.3,8.2,51.1"], [("https://data.geopf.fr/wms-r/wms", "ORTHOIMAGERY.ORTHOPHOTOS")], "IGN France"),
    "usa": ([f"{x},{y},{x + 7.3},{y + 6.3}" for x in range(-125, -67, 7) for y in range(24, 49, 6)], [], "USGS/NAIP, public domain"),
}  # fmt: skip
OLD = "ORTHOIMAGERY.ORTHOPHOTOS2006-2010"


def wms(url, layer, b):
    q = {"SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0", "LAYERS": layer, "STYLES": "", "CRS": "EPSG:3857",
         "BBOX": ",".join(map(str, b)), "WIDTH": PX, "HEIGHT": PX, "FORMAT": "image/jpeg"}  # fmt: skip
    return cv2.imdecode(np.frombuffer(get(f"{url}?{urllib.parse.urlencode(q)}", 45), np.uint8), cv2.IMREAD_COLOR)


def search(boxes):
    found = {}
    for b in boxes:
        rows = json.loads(get(API + urllib.parse.urlencode({"bbox": b, "limit": 4000}), 90))["results"]
        assert len(rows) < 4000, "more surveys than one answer holds"
        found |= {m["_id"]: m for m in rows}
    return list(found.values())


def box(lat, lon, side, east=0.0, north=0.0):
    """A square in Web Mercator, whose metres are stretched by 1/cos(latitude)."""
    k = 1 / math.cos(math.radians(lat))
    x = math.radians(lon) * 6378137 + east * k
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * 6378137 + north * k
    return x - side / 2 * k, y - side / 2 * k, x + side / 2 * k, y + side / 2 * k


def empty(img) -> bool:
    return img is None or img.std() < 8 or (img.min(2) > 250).mean() > 0.2 or (img.max(2) < 5).mean() > 0.2


def national(services, cut):
    """The first service that has a picture here: a state's map is blank outside its border."""
    if not services:
        return usgs(cut)
    for url, layer in services:
        try:
            img = wms(url, layer, cut)
        except (OSError, cv2.error):
            continue
        if not empty(img):
            return img
    return None


def middle(m):
    b = m["bbox"]
    return (b[1] + b[3]) / 2, (b[0] + b[2]) / 2


def choose() -> None:
    text = (Path(__file__).parent / "photo_sources.csv").read_text()
    used = {r["url"] for r in csv.DictReader(text.splitlines())}
    with ThreadPoolExecutor(12) as pool:
        rows = dict(zip(MAPS, pool.map(search, [v[0] for v in MAPS.values()]), strict=True))
    trained = np.array([middle(m) for r in rows.values() for m in r if m["uuid"] in used])
    out, taken = {}, set()
    for land, rs in rows.items():
        keep = []
        for m in sorted(rs, key=lambda m: m["_id"]):
            (lat, lon), b, lic = middle(m), m["bbox"], (m.get("properties") or {}).get("license") or ""
            w, h = (b[2] - b[0]) * 111320 * math.cos(math.radians(lat)), (b[3] - b[1]) * 110574
            if m["uuid"] in used or m.get("platform") != "uav" or not lic.startswith("CC") or min(w, h) < 190 or max(w, h) > 30_000:
                continue
            away = np.hypot((trained[:, 0] - lat) * 111, (trained[:, 1] - lon) * 111 * math.cos(math.radians(lat))).min()
            cell = round(lat * 40), round(lon * 40)
            if away < 2 or cell in taken:
                continue
            taken.add(cell)
            keep.append({"id": m["_id"], "url": m["uuid"], "bbox": b, "licence": lic, "provider": m.get("provider"),
                         "title": m.get("title"), "date": (m.get("acquisition_end") or "")[:10], "km_to_training": round(float(away), 1)})  # fmt: skip
        if land == "usa":
            keep = random.Random(0).sample(keep, min(150, len(keep)))
        out[land] = keep
        print(land, len(rs), "surveys,", len(keep), "chosen; nearest training survey km", min((k["km_to_training"] for k in keep), default=None))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "chosen.json").write_text(json.dumps(out, indent=1))


def take(land: str, m: dict) -> str:
    services = MAPS[land][1]
    b, rng = m["bbox"], random.Random(m["id"])
    try:
        with rasterio.Env(**ENV), rasterio.open(m["url"]) as src:
            if src.count < 3 or src.dtypes[0] != "uint8":
                return "not a colour photo"
            for k in range(8):
                s, t = (0.5, 0.5) if k == 0 else (rng.uniform(0.25, 0.75), rng.uniform(0.25, 0.75))
                at = b[1] + (b[3] - b[1]) * t, b[0] + (b[2] - b[0]) * s
                img, mask = read(src, box(*at, VIEW_M))
                if (mask > 0).mean() > 0.985 and (img.max(0) > 5).mean() > 0.97 and img.std() > 12:
                    break
            else:
                return "no full square"
        east, north = rng.uniform(-SHIFT_M, SHIFT_M), rng.uniform(-SHIFT_M, SHIFT_M)  # the view, seen from the map's middle
        cut = box(*at, MAP_M, -east, -north)
        pics = {0: cv2.cvtColor(img.transpose(1, 2, 0), cv2.COLOR_RGB2BGR), 1: national(services, cut)}
        if land == "france":
            pics["old"] = wms(services[0][0], OLD, cut)
        if any(empty(p) for p in pics.values()):
            return "no map picture"
        (OUT / f"{land}_{m['id']}.json").write_text(json.dumps([east, north]))
        for k, p in pics.items():
            cv2.imwrite(str(OUT / f"{land}_{m['id']}_{k}.jpg"), p, [cv2.IMWRITE_JPEG_QUALITY, 92])
    except (OSError, ValueError, rasterio.errors.RasterioError, cv2.error) as e:
        return "error " + type(e).__name__
    return "ok"


def main() -> None:
    if sys.argv[1] == "list":
        return choose()
    land = sys.argv[1]
    rows = json.loads((OUT / "chosen.json").read_text())[land]
    rows = [m for m in rows if not (OUT / f"{land}_{m['id']}_1.jpg").exists()]
    with ThreadPoolExecutor(8 if land != "usa" else 16) as pool:
        for m, r in zip(rows, pool.map(lambda m: take(land, m), rows), strict=True):
            print(land, m["id"], r, flush=True)


if __name__ == "__main__":
    main()
