"""Draw flights over the world: python -m visnav.plot <output.jpg>"""

import json
import sys

import cv2
import numpy as np

from visnav.area import ASTANA, ROOT


def main(out: str) -> None:
    a = ASTANA
    img = cv2.imread(str(a.dir / "preview.jpg"))
    scale = img.shape[1] / (a.east - a.west)
    img = (img * 0.55).astype(np.uint8)

    def px(x, y):
        return np.column_stack([(np.asarray(x) - a.west) * scale, (a.north - np.asarray(y)) * scale]).round().astype(np.int32)

    for p in a.patches(a.map_date):
        c = px([p.x0, p.x1], [p.y1, p.y0])
        cv2.rectangle(img, c[0].tolist(), c[1].tolist(), (255, 255, 255), 2, cv2.LINE_AA)
    good, bad = (80, 220, 255), (90, 90, 255)
    true = np.loadtxt(ROOT / "runs/with_gps/poses.csv", delimiter=",", skiprows=1)
    cv2.polylines(img, [px(true[:, 1], true[:, 2])], False, good, 4, cv2.LINE_AA)
    meta = json.loads((ROOT / "runs/gps_cut/flight.json").read_text())
    cut = next(e["t"] for e in meta["events"] if e["kind"] == "gps_cut")
    true = np.loadtxt(ROOT / "runs/gps_cut/poses.csv", delimiter=",", skiprows=1)
    after = true[true[:, 0] >= cut]
    path = px(after[:, 1], after[:, 2])
    cv2.polylines(img, [path], False, bad, 4, cv2.LINE_AA)
    cv2.circle(img, path[0].tolist(), 9, bad, -1, cv2.LINE_AA)
    cv2.drawMarker(img, path[-1].tolist(), bad, cv2.MARKER_TILTED_CROSS, 26, 5, cv2.LINE_AA)
    legend = [("With GPS: full route", good), ("GPS cut: where it really went", bad), ("Real photo on onboard map", (255, 255, 255))]
    cv2.rectangle(img, (20, 20), (560, 150), (25, 25, 25), -1)
    for i, (text, colour) in enumerate(legend):
        cv2.line(img, (38, 48 + 38 * i), (78, 48 + 38 * i), colour, 5, cv2.LINE_AA)
        cv2.putText(img, text, (92, 56 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main(sys.argv[1])
