"""The flight area and its coordinate frame.

Everything (world, onboard map, ground truth, metrics) uses one frame: metres east and north
of the home point, on the WGS84 ellipsoid. Convert at the edges, never in the middle.
"""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Patch:
    """One real satellite photo."""

    site: str
    date: str
    file: Path
    # Bounds in local metres.
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2


@dataclass(frozen=True)
class Area:
    name: str
    home_lat: float
    home_lon: float
    west: int  # bounds in local metres
    south: int
    tiles_x: int
    tiles_y: int
    world_date: str  # photos on the simulated ground
    map_date: str  # photos the drone carries as its map
    tile: int = 512  # metres

    @property
    def dir(self) -> Path:
        return ROOT / "data" / self.name

    @property
    def east(self) -> int:
        return self.west + self.tiles_x * self.tile

    @property
    def north(self) -> int:
        return self.south + self.tiles_y * self.tile

    @cached_property
    def crs(self) -> CRS:
        return CRS.from_proj4(
            f"+proj=aeqd +lat_0={self.home_lat} +lon_0={self.home_lon} +datum=WGS84 +units=m"
        )

    @cached_property
    def _tf(self) -> Transformer:
        return Transformer.from_crs(4326, self.crs, always_xy=True)

    def to_local(self, lat, lon):
        return self._tf.transform(np.asarray(lon, float), np.asarray(lat, float))

    def to_latlon(self, x, y):
        lon, lat = self._tf.transform(
            np.asarray(x, float), np.asarray(y, float), direction="INVERSE"
        )
        return lat, lon

    def patches(self, date: str) -> list[Patch]:
        sites = json.loads((ROOT / "experiments/01_astana_matching/sites.json").read_text())
        out = []
        for r in sites:
            file = self.dir / "fmow" / r["key"].replace("/", "_")
            if r["date"] != date or not file.exists():
                continue
            x0, y1 = self.to_local(r["y1"], r["x0"])
            x1, y0 = self.to_local(r["y1"] - r["ph"] * r["h"], r["x0"] + r["pw"] * r["w"])
            if x0 < self.west or x1 > self.east or y0 < self.south or y1 > self.north:
                continue
            site = r["key"].split("/")[-2]
            out.append(Patch(site, date, file, float(x0), float(y0), float(x1), float(y1)))
        return out


ASTANA = Area(
    name="astana",
    home_lat=51.1200,
    home_lon=71.4105,
    west=-1024,
    south=-1024,
    tiles_x=7,
    tiles_y=6,
    world_date="2016-05-28",
    map_date="2016-09-29",
)
