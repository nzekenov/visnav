"""Where am I without GPS? Camera odometry plus occasional map fixes, in a particle filter.

This is the only file the autoresearch loop may edit. Inputs are what a real drone has: camera
frames, PX4's attitude, and barometric height. It never sees the true position.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from visnav.camera import pixels_to_ground

# Odometry
FEATURES = 400
MIN_TRACKS = 25
INLIER_M = 0.5  # ground-plane agreement between tracked points
# Filter
PARTICLES = 2000
STEP_NOISE = 0.15  # metres per square root of metre travelled
SCALE_STD = 0.02  # height error makes every step too long or short by this fraction
YAW_STD_DEG = 2.0  # compass and camera mounting error
YAW_WALK_DEG = 0.05  # how fast that error may change, per square root of second
LANDING_M = 3.0  # blind below this means take-off or touchdown: assume no sideways motion
COAST_ACCEL = 1.5  # m/s^2 of unknown motion while the camera is blind
# Map fixes
MATCH_EVERY_S = 1.0
MIN_OVERLAP = 0.15  # share of the view expected to show a mapped patch
FIX_INLIERS = 60
FIX_INLIER_SHARE = 0.4
FIX_TOLERANCE_M = 3.0
FIX_MIN_SPREAD_M = 15.0  # false matches bunch up in one small area of the view
FIX_MAX_SCALE = 0.08
FIX_MAX_TURN_DEG = 8.0
FIX_STD_M = 4.0
FIX_YAW_STD_DEG = 2.0
FIX_OUTLIER = 0.02
RECOVER_SHARE = 0.1  # particles restarted at a fix that hardly any particle believes


@dataclass
class Job:
    """A request to compare one frame with one map patch."""

    t: float
    patch: int
    odometer: np.ndarray


class Navigator:
    def __init__(self, patches: np.ndarray, xy, std: float, seed: int = 0):
        self.patches = np.asarray(patches, float)
        self.rng = np.random.default_rng(seed)
        self.p = np.asarray(xy, float) + self.rng.normal(0, std, (PARTICLES, 2))
        self.scale = self.rng.normal(1, SCALE_STD, PARTICLES)
        self.yaw = self.rng.normal(0, np.radians(YAW_STD_DEG), PARTICLES)
        self.w = np.full(PARTICLES, 1 / PARTICLES)
        self.v = np.zeros(2)
        self.odometer = np.zeros(2)  # raw camera odometry, for ageing late fixes
        self.prev = None  # time, image, points, rotation, height
        self.last_match = -1e9
        self.fixes = 0

    # --- odometry ---------------------------------------------------------------------------

    def on_frame(self, t: float, gray: np.ndarray, R: np.ndarray, height: float) -> None:
        """gray is the camera image at half resolution."""
        if self.prev is not None:
            dt = t - self.prev[0]
            step = self._track(gray, R, height)
            if step is None:
                if height < LANDING_M:
                    self.v = np.zeros(2)
                step = self.v * dt
                extra = COAST_ACCEL * dt * max(dt, 1.0)
            else:
                self.v = 0.5 * self.v + 0.5 * step / dt
                extra = 0.0
            self._move(step, extra)
            self.yaw += self.rng.normal(0, np.radians(YAW_WALK_DEG) * np.sqrt(dt), PARTICLES)
        pts = cv2.goodFeaturesToTrack(gray, FEATURES, 0.01, 12)
        self.prev = (t, gray, pts, R, height)

    def _track(self, gray, R, height):
        _, old, pts, R0, h0 = self.prev
        if pts is None or len(pts) < MIN_TRACKS or height < 1.5 or h0 < 1.5:
            return None
        guess = None
        new, ok, _ = cv2.calcOpticalFlowPyrLK(old, gray, pts, guess, winSize=(21, 21), maxLevel=4)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, old, new, None, winSize=(21, 21), maxLevel=4)
        good = (ok.ravel() == 1) & (ok2.ravel() == 1)
        good &= np.abs(back - pts).reshape(-1, 2).max(1) < 0.7
        if good.sum() < MIN_TRACKS:
            return None
        a = pixels_to_ground(pts.reshape(-1, 2)[good] * 2.0, R0, h0)
        b = pixels_to_ground(new.reshape(-1, 2)[good] * 2.0, R, height)
        d = a - b
        near = np.hypot(*(d[:, None] - d[None]).transpose(2, 0, 1)) < INLIER_M
        inliers = near[near.sum(1).argmax()]
        if inliers.sum() < MIN_TRACKS:
            return None
        return d[inliers].mean(0)

    def _move(self, step, extra: float) -> None:
        self.odometer = self.odometer + step
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        dx = self.scale * (c * step[0] - s * step[1])
        dy = self.scale * (s * step[0] + c * step[1])
        spread = STEP_NOISE * np.sqrt(np.hypot(*step)) + extra
        self.p += np.column_stack([dx, dy]) + self.rng.normal(0, spread + 1e-6, self.p.shape)

    # --- map fixes --------------------------------------------------------------------------

    def next_job(self, t: float, height: float, view_m: float) -> Job | None:
        """Pick the patch most likely to be in view, if any."""
        if t - self.last_match < MATCH_EVERY_S or height < 60:
            return None
        half = view_m / 2
        x, y = self.p[:, :1], self.p[:, 1:]
        q = self.patches
        ox = np.clip(np.minimum(x + half, q[:, 2]) - np.maximum(x - half, q[:, 0]), 0, None)
        oy = np.clip(np.minimum(y + half, q[:, 3]) - np.maximum(y - half, q[:, 1]), 0, None)
        overlap = self.w @ (ox * oy) / view_m**2
        best = int(overlap.argmax())
        if overlap[best] < MIN_OVERLAP:
            return None
        self.last_match = t
        return Job(t, best, self.odometer.copy())

    def on_match(self, job: Job, a: np.ndarray, b: np.ndarray, conf: np.ndarray) -> bool:
        """a: points relative to the drone, b: the same points on the map, in metres."""
        solved = self._solve(a, b, conf)
        if solved is None:
            return False
        fix, turn = solved
        fix = fix + self.odometer - job.odometer  # the drone has moved on since the photo
        r2 = ((self.p - fix) ** 2).sum(1) / FIX_STD_M**2
        support = np.exp(-0.5 * r2)
        if self.w @ support < 0.05:
            # Meant to need a second fix that agrees. In fact these particles hold most of the weight at once, so a single
            # wrong fix moves the position until the next one: the known flaw in the README. Unchanged since the held-out flights.
            i = self.rng.choice(PARTICLES, int(RECOVER_SHARE * PARTICLES), replace=False)
            self.p[i] = fix + self.rng.normal(0, FIX_STD_M / 2, (len(i), 2))
            self.yaw[i] = turn + self.rng.normal(0, np.radians(FIX_YAW_STD_DEG), len(i))
            support[i] = np.exp(-0.5 * ((self.p[i] - fix) ** 2).sum(1) / FIX_STD_M**2)
            self.w[i] = 1 / PARTICLES
        heading = np.exp(-0.5 * ((self.yaw - turn) / np.radians(FIX_YAW_STD_DEG)) ** 2)
        self.w *= FIX_OUTLIER + support * heading
        self.w /= self.w.sum()
        self.fixes += 1
        if 1 / (self.w**2).sum() < PARTICLES / 2:
            self._resample()
        return True

    def _solve(self, a, b, conf):
        keep = conf > 0.3
        a, b = a[keep], b[keep]
        if len(a) < FIX_INLIERS:
            return None
        A, inl = cv2.estimateAffinePartial2D(
            a, b, method=cv2.RANSAC, ransacReprojThreshold=FIX_TOLERANCE_M, maxIters=2000
        )
        if A is None or inl.sum() < max(FIX_INLIERS, FIX_INLIER_SHARE * len(a)):
            return None
        spread = np.linalg.eigvalsh(np.cov(a[inl.ravel() > 0].T))[0] ** 0.5  # across the narrow side
        scale = np.hypot(A[0, 0], A[1, 0])
        turn = np.arctan2(A[1, 0], A[0, 0])
        if spread < FIX_MIN_SPREAD_M or abs(scale - 1) > FIX_MAX_SCALE or abs(np.degrees(turn)) > FIX_MAX_TURN_DEG:
            return None
        return A[:, 2], turn

    def _resample(self) -> None:
        u = (self.rng.random() + np.arange(PARTICLES)) / PARTICLES
        i = np.minimum(np.searchsorted(np.cumsum(self.w), u), PARTICLES - 1)
        self.p = self.p[i] + self.rng.normal(0, 0.3, (PARTICLES, 2))
        self.scale = self.scale[i] + self.rng.normal(0, 0.001, PARTICLES)
        self.yaw = self.yaw[i] + self.rng.normal(0, 0.001, PARTICLES)
        self.w = np.full(PARTICLES, 1 / PARTICLES)

    # --- output -----------------------------------------------------------------------------

    @property
    def position(self) -> np.ndarray:
        return self.w @ self.p

    @property
    def velocity(self) -> np.ndarray:
        s, y = self.w @ self.scale, self.w @ self.yaw
        c, n = np.cos(y), np.sin(y)
        return s * np.array([c * self.v[0] - n * self.v[1], n * self.v[0] + c * self.v[1]])

    @property
    def std(self) -> float:
        """One-axis position uncertainty in metres."""
        return float(np.sqrt((self.w @ (self.p - self.position) ** 2).mean()))
