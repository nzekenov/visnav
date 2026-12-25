"""Shared pieces: the real photos in local metres, and OpenStreetMap buildings drawn as a picture."""

import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from visnav.area import ASTANA, ROOT

HERE = Path(__file__).parent
OUT = ASTANA.dir / "outlines"
SOUTH, WEST, NORTH, EAST = 51.02, 71.25, 51.25, 71.62  # the box in fetch.py


def photos() -> list[dict]:
    """Every real photo with its bounds in local metres (east/north of home)."""
    out = []
    for r in json.loads((ROOT / "experiments/01_astana_matching/sites.json").read_text()):
        file = ASTANA.dir / "fmow" / r["key"].replace("/", "_")
        if not file.exists():
            continue
        x0, y1 = ASTANA.to_local(r["y1"], r["x0"])
        x1, y0 = ASTANA.to_local(r["y1"] - r["ph"] * r["h"], r["x0"] + r["pw"] * r["w"])
        out.append({"site": r["key"].split("/")[-2], "date": r["date"], "file": file,
                    "x0": float(x0), "x1": float(x1), "y0": float(y0), "y1": float(y1)})  # fmt: skip
    return sorted(out, key=lambda p: (p["site"], p["date"]))


def resample(p: dict, gsd: float) -> np.ndarray:
    size = round((p["x1"] - p["x0"]) / gsd), round((p["y1"] - p["y0"]) / gsd)
    return cv2.resize(cv2.imread(str(p["file"])), size, interpolation=cv2.INTER_AREA)


@cache
def rings(which: str) -> tuple[list, list]:
    """Outer and inner outlines of every building, in local metres."""
    outer, inner = [], []

    def add(into, pts):
        lat, lon = np.array([(q["lat"], q["lon"]) for q in pts]).T
        into.append(np.column_stack(ASTANA.to_local(lat, lon)))

    for e in json.loads((OUT / f"osm_{which}.json").read_text())["elements"]:
        if e["type"] == "way":
            add(outer, e["geometry"])
            continue
        for role, into in (("outer", outer), ("inner", inner)):
            parts = [[(q["lat"], q["lon"]) for q in m["geometry"]] for m in e["members"]
                     if m["type"] == "way" and m["role"] == role]  # fmt: skip
            while parts:  # join pieces that share end points
                ring = parts.pop()
                while ring[0] != ring[-1]:
                    k = next((k for k, q in enumerate(parts) if ring[-1] in (q[0], q[-1])), None)
                    if k is None:
                        break
                    q = parts.pop(k)
                    ring += q[1:] if q[0] == ring[-1] else q[-2::-1]
                add(into, [{"lat": a, "lon": b} for a, b in ring])
    return outer, inner


@cache
def boxes(which: str) -> list[np.ndarray]:
    """West, south, east, north of every outline, to skip the far ones quickly."""
    return [np.array([(*r.min(0), *r.max(0)) for r in g]).reshape(-1, 4) for g in rings(which)]


def draw(which: str, west: float, north: float, w_m: float, h_m: float, gsd: float) -> np.ndarray:
    """Share of each pixel covered by buildings, 0 to 1, north up."""
    k = 2  # drawn finer, then averaged
    img = np.zeros((round(h_m / gsd) * k, round(w_m / gsd) * k), np.uint8)
    for value, group, b in zip((255, 0), rings(which), boxes(which), strict=True):
        near = (
            (b[:, 2] > west) & (b[:, 0] < west + w_m) & (b[:, 3] > north - h_m) & (b[:, 1] < north)
        )
        for r in (group[i] for i in np.flatnonzero(near)):
            px = np.column_stack([r[:, 0] - west, north - r[:, 1]]) / gsd * k
            cv2.fillPoly(img, [np.round(px * 16).astype(np.int32)], value, shift=4)
    return (
        cv2.resize(img, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA).astype(np.float32)
        / 255
    )


def bounds() -> tuple[float, float, float, float]:
    """The city box in local metres: west, south, east, north, inside the downloaded area."""
    x, y = ASTANA.to_local([SOUTH, SOUTH, NORTH, NORTH], [WEST, EAST, WEST, EAST])
    return (
        float(max(x[0], x[2])),
        float(max(y[0], y[1])),
        float(min(x[1], x[3])),
        float(min(y[2], y[3])),
    )
