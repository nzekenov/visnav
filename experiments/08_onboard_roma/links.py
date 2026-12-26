"""How far each photo of a UAV-VisLoc flight moved against the next one, from SIFT, for the scale used in final_test.py.

Usage: links.py ZIP FLIGHT     for example: links.py ~/Downloads/05.zip 05. Writes data/visloc/05_links.npz
"""

import csv
import io
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from visnav.area import ROOT


def main() -> None:
    z, k = zipfile.ZipFile(sys.argv[1]), sys.argv[2]
    files = {Path(n).name: n for n in z.namelist()}
    photos = list(csv.DictReader(io.StringIO(z.read(f"{k}/{k}-UAV-coordinates.csv").decode("utf-8-sig"))))
    sift, last, index, moves = cv2.SIFT_create(1500), None, [], []
    for i, photo in enumerate(photos):
        img = cv2.imdecode(np.frombuffer(z.read(files[photo["filename"]]), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        s = 600 / max(img.shape)
        kp, d = sift.detectAndCompute(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), None)
        now = np.array([q.pt for q in kp], np.float32).reshape(-1, 2) / 300 - 1, d  # -1 to 1 across the photo
        before, last = last, now
        if before is None or before[1] is None or d is None or min(len(before[0]), len(now[0])) < 15:
            continue
        pairs = cv2.BFMatcher().knnMatch(before[1], d, k=2)
        good = [p[0] for p in pairs if len(p) > 1 and p[0].distance < 0.75 * p[1].distance]
        if len(good) < 15:
            continue
        a, b = before[0][[p.queryIdx for p in good]], now[0][[p.trainIdx for p in good]]
        A, inliers = cv2.estimateAffinePartial2D(b, a, ransacReprojThreshold=0.015)
        if A is not None and inliers.sum() >= 20:
            index.append(i - 1)
            moves.append(A[0, 2] - 1j * A[1, 2])
    out = ROOT / f"data/visloc/{k}_links.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, I=index, P=moves)
    print(len(index), "links of", len(photos) - 1)


if __name__ == "__main__":
    main()
