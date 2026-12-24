"""Match a north-up drone view against the photo patches of the onboard map with RoMa v2."""

from pathlib import Path

import cv2
import numpy as np

from visnav.area import ASTANA
from visnav.camera import north_up

GSD = 0.25
VIEW_M = 200.0
MARGIN_M = 10.0
MAX_POINTS = 1500


class OnboardMap:
    def __init__(self, area=ASTANA):
        m = np.load(area.dir / "map.npz")
        self.patches = m["patches"]  # x0, y0, x1, y1 in local metres
        self.crops = []  # image, west edge, north edge
        for x0, y0, x1, y1 in self.patches:
            c0 = round((x0 - MARGIN_M - m["west"]) / GSD)
            c1 = round((x1 + MARGIN_M - m["west"]) / GSD)
            r0 = round((m["north"] - y1 - MARGIN_M) / GSD)
            r1 = round((m["north"] - y0 + MARGIN_M) / GSD)
            self.crops.append(
                (m["bgr"][r0:r1, c0:c1].copy(), m["mask"][r0:r1, c0:c1] > 0,
                 float(m["west"] + c0 * GSD), float(m["north"] - r0 * GSD))
            )  # fmt: skip


class Matcher:
    """Returns matched point pairs; deciding whether to trust them is the navigator's job."""

    def __init__(self, onboard_map: OnboardMap, cache: Path | None = None):
        self.map, self.cache, self._model = onboard_map, cache, None
        self.computed = 0
        if cache:
            cache.mkdir(parents=True, exist_ok=True)

    @property
    def model(self):
        if self._model is None:
            from romav2 import RoMaV2

            self._model = RoMaV2()
            self._model.apply_setting("fast")  # 512 px, the kind of load a Jetson could carry
        return self._model

    def match(self, key: str, img, R, height: float, patch: int):
        """Pairs (view point relative to drone, map point), both in metres east/north."""
        file = self.cache / f"{key}_{patch}.npz" if self.cache else None
        if file and file.exists():
            d = np.load(file)
            return d["a"], d["b"], d["c"]
        view = north_up(img, R, height, VIEW_M, GSD)
        ref, mask, west, north = self.map.crops[patch]
        a, b, conf = self._run(view, ref)
        ij = np.clip(b.astype(int), 0, [ref.shape[1] - 1, ref.shape[0] - 1])
        keep = mask[ij[:, 1], ij[:, 0]] & (conf > 0.05)
        a, b, conf = a[keep][:MAX_POINTS], b[keep][:MAX_POINTS], conf[keep][:MAX_POINTS]
        a = np.column_stack([a[:, 0] * GSD - VIEW_M / 2, VIEW_M / 2 - a[:, 1] * GSD])
        b = np.column_stack([west + b[:, 0] * GSD, north - b[:, 1] * GSD])
        out = a.astype(np.float32), b.astype(np.float32), conf.astype(np.float32)
        self.computed += 1
        if file:
            np.savez(file, a=out[0], b=out[1], c=out[2])
        return out

    def _run(self, view, ref):
        import torch

        def tensor(im):
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            return torch.from_numpy(rgb).permute(2, 0, 1)[None].float().cuda() / 255

        with torch.inference_mode():
            preds = self.model.match(tensor(view), tensor(ref))
            pts, overlap, *_ = self.model.sample(preds, 2 * MAX_POINTS)
            a, b = self.model.to_pixel_coordinates(pts, *view.shape[:2], *ref.shape[:2])
        return a.cpu().numpy(), b.cpu().numpy(), overlap.cpu().numpy().ravel()
