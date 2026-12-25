"""Picture of some photos (May 2016) with the outlines at the place the search chose. Writes figure.jpg."""

import json

import city
import cv2
import numpy as np

GSD = 0.6


def main() -> None:
    rows = {
        (r["site"], r["date"]): r
        for r in json.loads((city.HERE / "results_now_300.json").read_text())
    }
    tiles = []
    for p in city.photos():
        if p["date"] != "2016-05-28":
            continue
        r = rows[p["site"], p["date"]]["real_city"]
        img = city.resample(p, GSD)
        osm = city.draw("now", p["x0"], p["y1"], p["x1"] - p["x0"], p["y1"] - p["y0"], GSD)
        found = np.load(city.OUT / f"found_{GSD}/{p['site']}_{p['date']}.npy")
        h, w = (min(a, b, c) for a, b, c in zip(img.shape, osm.shape, found.shape))
        img = img[:h, :w].copy()
        red = found[:h, :w] > 0.4
        img[red] = (img[red] * 0.55 + np.array([60, 60, 255]) * 0.45).astype(np.uint8)
        lines, _ = cv2.findContours(
            (osm[:h, :w] > 0.5).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        cv2.drawContours(img, lines, -1, (0, 255, 255), 2)
        img = cv2.resize(img, (420, 420), interpolation=cv2.INTER_AREA)
        good = r["rank"] == 1
        text = (
            f"found, {r['error_m']:.0f} m off"
            if good
            else f"wrong place, {r['error_m'] / 1000:.1f} km off"
        )
        bar = np.full((40, 420, 3), (70, 110, 30) if good else (40, 40, 150), np.uint8)
        cv2.putText(
            bar, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA
        )
        tiles.append(
            (good, np.pad(np.vstack([bar, img]), ((4, 4), (4, 4), (0, 0)), constant_values=255))
        )
    pick = [t for g, t in tiles if g][:5] + [t for g, t in tiles if not g][:3]
    cv2.imwrite(
        str(city.HERE / "figure.jpg"), np.vstack([np.hstack(pick[:4]), np.hstack(pick[4:])])
    )


if __name__ == "__main__":
    main()
