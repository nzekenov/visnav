"""Geometry of the downward camera. Frames: world east/north/up, body forward/left/up."""

import math

import cv2
import numpy as np

W, H = 1280, 960
FOCAL = W / 2 / math.tan(1.74 / 2)


def rotation(q) -> np.ndarray:
    """Body-to-world matrix from a quaternion w, x, y, z."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def px4_rotation(q) -> np.ndarray:
    """The same matrix from PX4's quaternion (body forward/right/down to north/east/down)."""
    ned = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
    return ned @ rotation(q) @ np.diag([1.0, -1.0, -1.0])


def quaternion_at(t: float, rows: np.ndarray) -> np.ndarray:
    """Attitude at time t from rows of (time, w, x, y, z). 20 ms of error here doubles speed noise."""
    k = int(np.clip(np.searchsorted(rows[:, 0], t), 1, len(rows) - 1))
    (t0, *q0), (t1, *q1) = rows[k - 1], rows[k]
    q0, q1 = np.array(q0), np.array(q1)
    if q0 @ q1 < 0:
        q1 = -q1
    a = np.clip((t - t0) / max(t1 - t0, 1e-6), 0, 1)
    return (1 - a) * q0 + a * q1  # rotation() normalises


def euler(deg) -> np.ndarray:
    r, p, y = np.radians(deg)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def pixels_to_ground(px: np.ndarray, R: np.ndarray, height: float) -> np.ndarray:
    """Where pixels (full resolution) hit flat ground, in metres east/north of the drone."""
    d = np.column_stack(
        [-(px[:, 1] - H / 2) / FOCAL, -(px[:, 0] - W / 2) / FOCAL, -np.ones(len(px))]
    )
    g = d @ R.T
    return g[:, :2] * (height / -g[:, 2:])


def ground_to_pixels(xy: np.ndarray, R: np.ndarray, height: float) -> np.ndarray:
    b = np.column_stack([xy, np.full(len(xy), -height)]) @ R
    return np.column_stack([W / 2 - FOCAL * b[:, 1] / -b[:, 2], H / 2 - FOCAL * b[:, 0] / -b[:, 2]])


def north_up(img: np.ndarray, R: np.ndarray, height: float, size_m: float, gsd: float):
    """View of flat ground from straight above, north up, centred below the drone."""
    n = round(size_m / gsd)
    corners = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    ground = np.column_stack([corners[:, 0] * gsd - size_m / 2, size_m / 2 - corners[:, 1] * gsd])
    src = np.float32(ground_to_pixels(ground, R, height))
    P = cv2.getPerspectiveTransform(corners, src)
    return cv2.warpPerspective(img, P, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
