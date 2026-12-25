"""Find buildings in the real satellite photos and save a building probability picture for each.

Detector: geobase/dinov3s-buildings (CC-BY-4.0; DINOv3 backbone under its own licence), run on the CPU.
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import city
import cv2
import numpy as np
import onnxruntime as ort

from visnav.area import ROOT

GSD = 0.6  # metres per pixel shown to the detector
WINDOW, STRIDE = 256, 128
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


def detect(net, bgr: np.ndarray) -> np.ndarray:
    """Building probability, averaged over overlapping windows. (The other outputs are edges and centres.)"""
    h, w = bgr.shape[:2]
    x = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - MEAN) / STD
    total, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    ramp = np.minimum(np.arange(WINDOW) + 1, np.arange(WINDOW)[::-1] + 1).astype(np.float32)
    win = np.minimum.outer(ramp, ramp)
    for r in sorted({*range(0, h - WINDOW, STRIDE), h - WINDOW}):
        for c in sorted({*range(0, w - WINDOW, STRIDE), w - WINDOW}):
            t = x[r : r + WINDOW, c : c + WINDOW].transpose(2, 0, 1)[None]
            z = net.run(None, {"image": t})[0][0, 0]
            total[r : r + WINDOW, c : c + WINDOW] += win / (1 + np.exp(-z))
            weight[r : r + WINDOW, c : c + WINDOW] += win
    return total / weight


def main() -> None:
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 3
    net = ort.InferenceSession(
        ROOT / "data/models/dinov3s-buildings.onnx", opt, ["CPUExecutionProvider"]
    )
    gsd = float(sys.argv[1]) if len(sys.argv) > 1 else GSD
    out = city.OUT / f"found_{gsd}"
    out.mkdir(parents=True, exist_ok=True)

    def one(p):
        prob = detect(net, city.resample(p, gsd))
        np.save(out / f"{p['site']}_{p['date']}.npy", prob.astype(np.float16))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(one, city.photos()))


if __name__ == "__main__":
    main()
