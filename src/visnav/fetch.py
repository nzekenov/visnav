"""Download the satellite photos, OpenStreetMap as it was on the photo date, and Sentinel-2 colours.

python -m visnav.fetch photos|osm|sentinel
"""

import json
import sys
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.vrt import WarpedVRT

from visnav.area import ASTANA, ROOT, Area

AGENT = {"User-Agent": "visnav/0.1"}
FMOW = "https://spacenet-dataset.s3.amazonaws.com/Hosted-Datasets/fmow/fmow-rgb/"


def _bbox(area: Area) -> tuple[float, float, float, float]:
    lat, lon = area.to_latlon(
        [area.west, area.east, area.west, area.east], [area.south, area.south, area.north, area.north]
    )
    return lat.min(), lon.min(), lat.max(), lon.max()


def osm(area: Area) -> None:
    s, w, n, e = _bbox(area)
    box = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    keys = ("building", "highway", "natural", "waterway", "landuse", "leisure", "amenity")
    parts = "".join(f"way[{k}]{box};" for k in keys) + f"relation[building]{box};"
    parts += f"relation[natural=water]{box};"
    query = f'[out:json][timeout:50][date:"{area.world_date}T00:00:00Z"];({parts});out geom;'
    body = urllib.parse.urlencode({"data": query}).encode()
    req = urllib.request.Request("https://overpass-api.de/api/interpreter", body, AGENT)
    data = json.load(urllib.request.urlopen(req, timeout=60))
    (area.dir / "osm.json").write_text(json.dumps(data))
    print("osm elements:", len(data["elements"]))


def sentinel(area: Area) -> None:
    lat, lon = area.to_latlon((area.west + area.east) / 2, (area.south + area.north) / 2)
    found = []
    for collection in ("sentinel-2-c1-l2a", "sentinel-2-l2a"):
        for year in (2016, 2017, 2018):
            q = {
                "collections": [collection],
                "intersects": {"type": "Point", "coordinates": [float(lon), float(lat)]},
                "datetime": f"{year}-05-01T00:00:00Z/{year}-08-31T00:00:00Z",
                "query": {"eo:cloud_cover": {"lt": 5}},
                "limit": 20,
            }
            req = urllib.request.Request(
                "https://earth-search.aws.element84.com/v1/search",
                json.dumps(q).encode(),
                {**AGENT, "Content-Type": "application/json"},
            )
            for f in json.load(urllib.request.urlopen(req, timeout=20))["features"]:
                found.append((f["properties"]["datetime"][:10], f["assets"]["visual"]["href"]))
    if not found:
        raise SystemExit("no clear Sentinel-2 image")
    target = np.datetime64(area.world_date)
    found.sort(key=lambda t: abs((np.datetime64(t[0]) - target).astype(int)))
    date, href = found[0]
    w, h = (area.east - area.west) // 8, (area.north - area.south) // 8
    transform = from_bounds(area.west, area.south, area.east, area.north, w, h)
    with (
        rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"),
        rasterio.open(href) as src,
        WarpedVRT(
            src, crs=area.crs, transform=transform, width=w, height=h, resampling=Resampling.cubic
        ) as vrt,
    ):
        np.save(area.dir / "sentinel.npy", vrt.read([1, 2, 3]))
    print("sentinel date:", date)


def photos(area: Area) -> None:
    """Satellite photos from the fMoW dataset (non-commercial licence, saved next to them)."""
    out = area.dir / "fmow"
    out.mkdir(parents=True, exist_ok=True)
    sites = json.loads((ROOT / "experiments/01_astana_matching/sites.json").read_text())
    for key in ["LICENSE", *(s["key"] for s in sites)]:
        file = out / key.replace("/", "_")
        if not file.exists():
            req = urllib.request.Request(FMOW + key, headers=AGENT)
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                print("not in the archive, skipped:", key)  # expected for a few; none is used
                continue
            file.write_bytes(data)
    print(f"{len(list(out.glob('*.jpg')))} of {len(sites)} photos in {out}")


if __name__ == "__main__":
    {"osm": osm, "sentinel": sentinel, "photos": photos}[sys.argv[1]](ASTANA)
