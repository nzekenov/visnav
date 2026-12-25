"""Where in the whole city was this photo taken? Building outlines only, no starting guess.

The detected buildings are slid over every position of the OpenStreetMap building map, at each heading and scale
the compass and altimeter allow, and scored by normalised correlation.

Usage: locate.py [now|2016-09-29] [view size in metres]
"""

import json
import sys

import city
import cv2
import numpy as np
import torch

GSD = 4.0  # city-wide search
FINE = 1.0  # refinement around the best places
TURNS = np.arange(-10, 10.1, 2)  # degrees around the compass heading
SCALES = (0.95, 1.0, 1.05)
SAME_M = 50.0  # candidates closer than this are one place
LEAD = 0.1  # confident when the best place beats the second by this much


def disc(n: int) -> np.ndarray:
    """The part of a square view that stays in sight whatever the heading."""
    r = np.arange(n) - (n - 1) / 2
    return (np.hypot(*np.meshgrid(r, r)) < n / 2).astype(np.float32)


def slide(fft, shape, kernel):
    """Sum of map times kernel, with the kernel's centre at every map pixel."""
    k = torch.zeros(shape, device="cuda")
    h, w = kernel.shape
    k[:h, :w] = torch.from_numpy(kernel).cuda()
    k = torch.roll(k, (-(h // 2), -(w // 2)), (0, 1))
    return torch.fft.irfft2(fft * torch.fft.rfft2(k).conj(), s=shape)


class Search:
    """Normalised correlation of a round building pattern with every place on one map picture."""

    def __init__(self, picture: np.ndarray, n: int):
        self.n, self.disc, self.shape = n, disc(n), picture.shape
        m = torch.from_numpy(picture).cuda()
        self.fft = torch.fft.rfft2(m)
        area = self.disc.sum()
        mean = slide(self.fft, self.shape, self.disc) / area
        var = slide(torch.fft.rfft2(m**2), self.shape, self.disc) / area - mean**2
        # Nearly empty ground would give wild scores, so its spread is held up to that of 1 % buildings.
        self.norm = (area * var.clamp(min=0.01)).sqrt()

    def best(self, found: np.ndarray, turns=TURNS):
        """Highest score over headings and scales, for every map pixel."""
        out = torch.full(self.shape, -1.0, device="cuda")
        c = (self.n - 1) / 2
        for s in SCALES:
            for a in turns:
                f = cv2.warpAffine(
                    found, cv2.getRotationMatrix2D((c, c), float(a), s), (self.n, self.n)
                )
                f = (f - (f * self.disc).sum() / self.disc.sum()) * self.disc
                size = np.sqrt((f**2).sum())
                if size > 1e-6:
                    out = torch.maximum(
                        out, slide(self.fft, self.shape, (f / size).astype(np.float32)) / self.norm
                    )
        return out


class City:
    def __init__(self, which: str, view_m: float):
        self.which, self.view = which, view_m
        self.west, south, east, self.north = city.bounds()
        n = [
            1024 * int(d / GSD / 1024) for d in (self.north - south, east - self.west)
        ]  # quick sizes for the FFT
        h, w = [min(6 * 1024, v) for v in n]
        self.km2 = h * w * GSD**2 / 1e6
        self.search = Search(
            city.draw(which, self.west, self.north, w * GSD, h * GSD, GSD), round(view_m / GSD)
        )

    def scores(self, view):
        """City-wide score picture. view(gsd) gives the detected buildings as a square picture."""
        return self.search.best(view(GSD))

    def places(
        self, view, scores, k: int = 5, guess=None, radius=None
    ) -> list[tuple[float, float, float]]:
        """Best places (score, east, north), optionally only within a radius of a guess."""
        best = scores.clone()
        if guess is not None:
            y = self.north - torch.arange(self.shape[0], device="cuda")[:, None] * GSD - guess[1]
            x = self.west + torch.arange(self.shape[1], device="cuda")[None] * GSD - guess[0]
            best[x**2 + y**2 > radius**2] = -1
        r, out = round(SAME_M / GSD), []
        for _ in range(k):
            y, x = divmod(int(best.argmax()), self.shape[1])
            best[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1] = -1
            # The kernel of an even size sits half a pixel off centre.
            out.append(self.refine(view(FINE), self.west + x * GSD, self.north - y * GSD))
        return sorted(out, reverse=True)

    @property
    def shape(self):
        return self.search.shape

    def refine(self, found, x: float, y: float) -> tuple[float, float, float]:
        n = 512
        w, u = x - n * FINE / 2, y + n * FINE / 2
        best = Search(city.draw(self.which, w, u, n * FINE, n * FINE, FINE), found.shape[0]).best(
            found
        )
        m, c = round(SAME_M / 2), n // 2
        near = best[c - m : c + m + 1, c - m : c + m + 1]
        j, i = divmod(int(near.argmax()), near.shape[1])
        return float(near[j, i]), w + (c - m + i) * FINE, u - (c - m + j) * FINE


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "now"
    view = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0
    town = City(which, view)
    rng = np.random.default_rng(0)
    rows = []
    for p in city.photos():
        prob = np.load(city.OUT / f"found_0.6/{p['site']}_{p['date']}.npy").astype(np.float32)
        heading = rng.uniform(-8, 8)  # unknown compass error

        def look(gsd, prob=prob, heading=heading):
            """The middle of the photo, turned by the compass error."""
            n, (h, w), s = round(view / gsd), prob.shape, 0.6 / gsd
            M = cv2.getRotationMatrix2D((w / 2 - 0.5, h / 2 - 0.5), heading, s)
            M[:, 2] += [n / 2 - w / 2, n / 2 - h / 2]
            return cv2.warpAffine(cv2.GaussianBlur(prob, (0, 0), 0.5 / s), M, (n, n))

        def mirrored(gsd, look=look):
            return look(gsd)[:, ::-1].copy()  # exists nowhere: any confident answer is false

        x, y = (p["x0"] + p["x1"]) / 2, (p["y0"] + p["y1"]) / 2
        row = {
            "site": p["site"],
            "date": p["date"],
            "found_share": round(float(look(GSD).mean()), 2),
        }
        for name, f in (("real", look), ("mirrored", mirrored)):
            scores = town.scores(f)
            for radius in (None, 2000, 500):
                guess = None
                if radius:  # a guess that is wrong by up to 70 % of the search radius
                    a, d = rng.uniform(0, 2 * np.pi), radius * 0.7 * rng.uniform() ** 0.5
                    guess = x + d * np.cos(a), y + d * np.sin(a)
                top = town.places(f, scores, 5, guess, radius)
                err = [round(float(np.hypot(a - x, b - y)), 1) for _, a, b in top]
                row[f"{name}_{radius or 'city'}"] = {
                    "error_m": err[0], "rank": next((i + 1 for i, e in enumerate(err) if e < SAME_M), None),
                    "score": round(top[0][0], 3), "lead": round(top[0][0] - top[1][0], 3)}  # fmt: skip
        rows.append(row)
    print(f"map {which}, view {view:.0f} m, {town.km2:.0f} km2, {len(rows)} photos")
    for radius in ("city", 2000, 500):
        real, fake = [r[f"real_{radius}"] for r in rows], [r[f"mirrored_{radius}"] for r in rows]
        hit = [r for r in real if r["rank"] == 1]
        sure = [r for r in real if r["lead"] >= LEAD]
        e = np.median([r["error_m"] for r in hit]) if hit else float("nan")
        print(f"  search {radius}: first guess right {len(hit)}, error then {e:.1f} m, right in top 5 "
              f"{sum(r['rank'] is not None for r in real)}; confident {len(sure)}, of those wrong "
              f"{sum(r['rank'] != 1 for r in sure)}; mirrored confident {sum(r['lead'] >= LEAD for r in fake)}, "
              f"largest wrong lead {max(r['lead'] for r in fake + [r for r in real if r['rank'] != 1])}")  # fmt: skip
    (city.HERE / f"results_{which}_{view:.0f}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
