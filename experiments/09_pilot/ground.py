"""Cutting the local map piece a pose looks at (PiLoT v2, supplement II-B): footprint, one homography, ground points."""

import cv2
import numpy as np

SIDE = 512


def corners_on_ground(R, C, K, height_at, side=SIDE):
    """Where the rays through the four picture corners meet the ground. K: fx fy cx cy. R: world to camera."""
    px = np.array([[-0.5, -0.5], [side - 0.5, -0.5], [side - 0.5, side - 0.5], [-0.5, side - 0.5]])
    rays = np.column_stack([(px - K[2:]) / K[:2], np.ones(4)]) @ R
    rays[:, 2] = np.minimum(rays[:, 2], -0.15)  # near the horizon: stop at a finite distance
    s = (C[2] - height_at(C[None, :2])) / -rays[:, 2]
    for _ in range(8):  # walk to the ground surface; exact at once where it is flat
        p = C + s[:, None] * rays
        s = s + (p[:, 2] - height_at(p[:, :2])) / -rays[:, 2]
    return (C + s[:, None] * rays)[:, :2]


def cut(img, to_pixels, quad, side=SIDE, border=0):
    """Map piece with the quad's corners at its own corners, and the function from its pixels to metres."""
    square = np.float32([[-0.5, -0.5], [side - 0.5, -0.5], [side - 0.5, side - 0.5], [-0.5, side - 0.5]])
    P = cv2.getPerspectiveTransform(square, np.float32(to_pixels(quad)))
    G = cv2.getPerspectiveTransform(square, np.float32(quad - quad.mean(0)))
    out = [cv2.warpPerspective(i, P, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=border)
           for i in img]  # fmt: skip

    def metres(px):
        q = np.column_stack([px, np.ones(len(px))]) @ G.T
        return q[:, :2] / q[:, 2:] + quad.mean(0)

    return out, metres
