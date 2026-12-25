"""LightGlue behind the same interface as the project's RoMa v2 matcher.

Needs `pip install git+https://github.com/cvg/LightGlue`. SuperPoint's weights are for non-commercial use only.
"""

import cv2
import numpy as np

from visnav import matcher

KEYPOINTS = 4096
SHRINK = 1.0  # below 1, both images are made coarser first
NAMES = ["roma", "aliked", "disk", "superpoint"]


class LightGlueMatcher(matcher.Matcher):
    def __init__(self, onboard_map, features: str, cache=None):
        super().__init__(onboard_map, cache)
        import lightglue

        extractor = {
            "aliked": lightglue.ALIKED,
            "disk": lightglue.DISK,
            "superpoint": lightglue.SuperPoint,
        }[features]
        self.extractor = extractor(max_num_keypoints=KEYPOINTS).eval().cuda()
        self.glue = lightglue.LightGlue(features=features).eval().cuda()

    def _run(self, view, ref):
        import torch

        def extract(im):
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            if SHRINK != 1:
                rgb = cv2.resize(rgb, None, fx=SHRINK, fy=SHRINK, interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().cuda() / 255
            return self.extractor.extract(x, resize=None)

        with torch.inference_mode():
            f0, f1 = extract(view), extract(ref)
            out = self.glue({"image0": f0, "image1": f1})
            pairs, scores = out["matches"][0], out["scores"][0]
            order = scores.argsort(descending=True)
            pairs, scores = pairs[order], scores[order]
            a, b = f0["keypoints"][0][pairs[:, 0]], f1["keypoints"][0][pairs[:, 1]]
        return a.cpu().numpy() / SHRINK, b.cpu().numpy() / SHRINK, scores.cpu().numpy()


def make(name: str, onboard_map=None, cache=None):
    if name == "roma":
        return matcher.Matcher(onboard_map, cache)
    return LightGlueMatcher(onboard_map, name, cache)


def geometry(a: np.ndarray, b: np.ndarray):
    """Position, agreeing points (0 if scale, heading or spread is implausible), and plain agreeing points."""
    from visnav import navigator as n

    if len(a) < 6:
        return None, 0, 0
    cv2.setRNGSeed(0)
    A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=n.FIX_TOLERANCE_M,
                                         maxIters=2000)  # fmt: skip
    if A is None or inl.sum() < 4:
        return None, 0, 0
    spread = max(np.linalg.eigvalsh(np.cov(a[inl.ravel() > 0].T))[0], 0) ** 0.5
    scale, turn = np.hypot(A[0, 0], A[1, 0]), np.degrees(np.arctan2(A[1, 0], A[0, 0]))
    ok = (
        spread >= n.FIX_MIN_SPREAD_M
        and abs(scale - 1) <= n.FIX_MAX_SCALE
        and abs(turn) <= n.FIX_MAX_TURN_DEG
    )
    return A[:, 2], int(inl.sum()) if ok else 0, int(inl.sum())
