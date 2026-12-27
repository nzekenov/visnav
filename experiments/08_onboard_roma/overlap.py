"""How close are the satellite training places to the final-test flights?

The fMoW photo metadata has no coordinates, but it has the country, the UTM zone, the time and the sun's direction.
Time and sun direction together give the place. Two photos of the same place show how exact that is.
Usage: overlap.py
"""

import json
import urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

from data import BASE, HOST, OUT, get, listing

# Flight: latitude, longitude
FLIGHTS = {"05": (24.659, 102.353), "06": (32.360, 109.646), "10": (40.347, 115.785)}


def sun(when: datetime, lat, lon):
    """Unit vector to the sun (east, north, up), good to about 0.01 degree."""
    n = (when - datetime.fromisoformat("2000-01-01T12:00:00+00:00")).total_seconds() / 86400
    g = np.radians(357.529 + 0.98560028 * n)
    ecl = np.radians(280.459 + 0.98564736 * n + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    tilt = np.radians(23.439 - 0.00000036 * n)
    ra, dec = np.arctan2(np.cos(tilt) * np.sin(ecl), np.cos(ecl)), np.arcsin(np.sin(tilt) * np.sin(ecl))
    h = np.radians(280.46061837 + 360.98564736629 * n) + np.radians(lon) - ra
    a = np.radians(lat)
    return np.stack([-np.cos(dec) * np.sin(h), np.sin(dec) * np.cos(a) - np.cos(dec) * np.cos(h) * np.sin(a),
                     np.sin(dec) * np.sin(a) + np.cos(dec) * np.cos(h) * np.cos(a)])  # fmt: skip


def locate(m: dict):
    """Search the UTM cell (6 degrees wide), ever finer, for the place where the sun stands as recorded."""
    zone, band = int(m["utm"][:-1]), "CDEFGHJKLMNPQRSTUVWX".index(m["utm"][-1])
    lat, lon, half = -76 + 8 * band, -183 + 6 * zone, 6.0
    az, el = np.radians(float(m["sun_azimuth_dbl"])), np.radians(float(m["sun_elevation_dbl"]))
    seen = np.array([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)])
    when = datetime.fromisoformat(m["timestamp"])
    for _ in range(12):
        la, lo = np.meshgrid(np.linspace(lat - half, lat + half, 41), np.linspace(lon - half, lon + half, 41))
        err = np.linalg.norm(sun(when, la, lo) - seen[:, None, None], axis=0)
        k = np.unravel_index(err.argmin(), err.shape)
        lat, lon, half = la[k], lo[k], half / 3
    return lat, lon, float(np.degrees(err.min()))


def km(a, b) -> float:
    return float(np.hypot((a[0] - b[0]) * 111, (a[1] - b[1]) * 111 * np.cos(np.radians(a[0]))))


def read(site: str, n: int):
    name = site.rsplit("_", 1)[0]
    try:
        try:
            return json.loads(get(f"{HOST}{BASE}{name}/{site}/{site}_{n}_rgb.json"))
        except OSError:
            keys = [k for k, _ in listing(f"{BASE}{name}/{site}/") if k.endswith("_rgb.jpg")]
            return json.loads(get(HOST + urllib.parse.quote(keys[-1 if n else 0][:-3] + "json")))
    except (OSError, IndexError):
        return None


def main() -> None:
    sites = sorted({p.name.rsplit("_", 1)[0] for p in OUT.glob("*_0.jpg") if not p.name.startswith("oam")})
    with ThreadPoolExecutor(64) as pool:
        meta = dict(zip(sites, pool.map(lambda s: read(s, 0), sites), strict=True))
        print(len(sites), "places,", sum(m is None for m in meta.values()), "without metadata")
        count = Counter(m["country_code"] for m in meta.values() if m)
        print(len(count), "countries; in China:", count["CHN"], "; most:", count.most_common(6))
        china = [s for s, m in meta.items() if m and m["country_code"] == "CHN"]
        second = dict(zip(china, pool.map(lambda s: read(s, 1), china), strict=True))
    at = {s: locate(meta[s]) for s in china}
    apart = [km(at[s], locate(m)) for s, m in second.items() if m and m["timestamp"] != meta[s]["timestamp"]]
    print("same place from two photos, km apart: middle", *np.round(np.percentile(apart, [50, 90, 100]), 1), "(50, 90, 100%)")
    for k, spot in FLIGHTS.items():
        print("flight", k, "nearest:", sorted((round(km(spot, p)), s, meta[s]["utm"]) for s, p in at.items())[:4], "km")


if __name__ == "__main__":
    main()
