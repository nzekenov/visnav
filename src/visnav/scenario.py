"""Random but repeatable test flights.

Development seeds are used for tuning. Held-out seeds are flown only after tuning has ended.
"""

from dataclasses import asdict, dataclass
from itertools import pairwise

import cv2
import numpy as np

from visnav.area import ASTANA

DEV_SEEDS = tuple(range(1, 7))
HELD_OUT_SEEDS = tuple(range(101, 113))
SITES = (
    "hospital_276", "fountain_106", "fountain_115", "shopping_mall_863",
    "fountain_900", "police_station_878", "construction_site_270",
)  # fmt: skip


@dataclass(frozen=True)
class Scenario:
    seed: int
    route: tuple[str, ...]
    cut_after: int  # GPS is lost on reaching this stop (1 = first stop)
    wind: tuple[float, float]  # m/s towards east, north
    # Errors the navigator is not told about.
    mount_deg: tuple[float, float, float]  # camera misalignment: roll, pitch, yaw
    height_scale: float
    gain: float  # exposure
    blur_px: float
    noise: float  # grey levels

    def to_dict(self) -> dict:
        return asdict(self)

    def degrade(self, img: np.ndarray, t: float) -> np.ndarray:
        """Apply this flight's camera flaws; the same frame always gets the same noise."""
        out = cv2.GaussianBlur(img, (0, 0), self.blur_px).astype(np.float32) * self.gain
        rng = np.random.default_rng([self.seed, round(t * 1000)])
        out += rng.standard_normal(img.shape[:2], np.float32)[..., None] * self.noise
        return np.clip(out, 0, 255).astype(np.uint8)


def make(seed: int) -> Scenario:
    rng = np.random.default_rng(seed)
    centers = {p.site: np.array(p.center) for p in ASTANA.patches(ASTANA.map_date)}
    # Random order, but no more than 7 km in total so that every flight fits one battery.
    while True:
        route = tuple(rng.permutation(SITES)[: rng.integers(5, 8)])
        pts = [np.zeros(2), *(centers[s] for s in route), np.zeros(2)]
        if sum(np.hypot(*(b - a)) for a, b in pairwise(pts)) < 7000:
            break
    speed, direction = rng.uniform(0, 8), rng.uniform(0, 2 * np.pi)
    return Scenario(
        seed=seed,
        route=tuple(str(s) for s in route),
        cut_after=int(rng.integers(1, 4)),
        wind=(round(float(speed * np.cos(direction)), 2), round(float(speed * np.sin(direction)), 2)),
        mount_deg=tuple(round(float(v), 3) for v in rng.normal(0, 0.5, 3)),
        height_scale=round(float(rng.normal(1, 0.01)), 4),
        gain=round(float(rng.uniform(0.7, 1.25)), 3),
        blur_px=round(float(rng.uniform(0.4, 1.2)), 2),
        noise=round(float(rng.uniform(2, 7)), 2),
    )


if __name__ == "__main__":
    for s in (*DEV_SEEDS, *HELD_OUT_SEEDS):
        print(make(s))
