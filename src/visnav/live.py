"""Run the navigator during a flight and feed its position to PX4.

It sees what an onboard computer would: camera frames, PX4's attitude and height, and the last
position from before GPS was lost. It never opens poses.csv, the simulator's true position.
"""

import os
import queue
import threading
import time

import cv2
import numpy as np
from pymavlink import mavutil

from visnav import camera, matcher, navigator
from visnav.scenario import Scenario

mav = mavutil.mavlink
# What PX4 is told about accuracy. Claiming more makes it bend its attitude to follow camera noise,
# and the camera navigation needs that attitude.
MIN_STD_M = float(os.environ.get("VISNAV_POS_STD", "3.0"))
VEL_STD = float(os.environ.get("VISNAV_VEL_STD", "3.0"))
JUMP_M = 8.0  # a larger correction is announced to PX4 as a reset


def _turn(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class LiveNavigator:
    """Threads: one follows the camera, one runs the slow map matching."""

    # Use horizontal position and velocity. Photo to PX4 takes about 75 ms here, plus half the
    # 200 ms between photos.
    PX4_PARAMS = {"EKF2_EV_CTRL": 5, "EKF2_EV_DELAY": 175.0}  # noqa: RUF012


    def __init__(self, drone, run_dir, sc: Scenario, use_map: bool = True):
        self.drone, self.sc, self.use_map = drone, sc, use_map
        self.frames = run_dir / "frames"
        self.mount = camera.euler(sc.mount_deg)
        self.map = matcher.OnboardMap()
        self.matcher = matcher.Matcher(self.map)
        self.jobs: queue.Queue = queue.Queue(1)
        self.results: queue.Queue = queue.Queue()
        self.running, self.error = False, None
        self.log: list[tuple] = []  # t, x, y, std, delay
        self.match_log: list[tuple] = []  # t, patch, accepted, seconds
        self.threads: list[threading.Thread] = []
        if use_map:  # load the network before take-off, not in the air
            blank = np.zeros((camera.H, camera.W, 3), np.uint8)
            self.matcher.match("warm-up", blank, np.eye(3), 120.0, 0)

    def start(self, t: float, xy, seed: int = 0) -> None:
        """xy: last trusted position (east, north), at time t."""
        self.nav = navigator.Navigator(self.map.patches, xy, 1.5, seed)
        self.t0, self.running = t, True
        for work in (self._follow, self._match):
            th = threading.Thread(target=self._guard, args=(work,), daemon=True)
            th.start()
            self.threads.append(th)

    def stop(self) -> None:
        self.running = False
        for th in self.threads:
            th.join(10)

    def _guard(self, work) -> None:
        try:
            work()
        except Exception as e:  # noqa: BLE001 - reported by the flight loop
            self.error = e
            self.running = False

    def _newest(self, after: str) -> str | None:
        names = [e.name for e in os.scandir(self.frames) if e.name.endswith(".jpg") and e.name > after]
        return max(names, default=None)

    def _follow(self) -> None:
        last = f"{round(self.t0 * 1000):08d}.jpg"
        resets, shown, odo = 0, None, None
        while self.running:
            name = self._newest(last)
            if name is None:
                time.sleep(0.01)
                continue
            last = name
            t = int(name[:-4]) / 1000
            att, height = self.drone.state_at(t)
            if att is None:
                continue
            img = self.sc.degrade(cv2.imread(str(self.frames / name)), t)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            # The navigator assumes a perfectly mounted camera and a true height; neither holds.
            R = camera.px4_rotation(att) @ self.mount.T
            h = height * self.sc.height_scale
            self.nav.on_frame(t, gray, R, max(h, 0.1))
            while not self.results.empty():
                job, result, seconds = self.results.get()
                ok = self.nav.on_match(job, *result)
                self.match_log.append((job.t, job.patch, ok, seconds))
            if self.use_map and self.jobs.empty():
                job = self.nav.next_job(t, h, matcher.VIEW_M)
                if job:
                    self.jobs.put((job, img, R, h))
            delay = self.drone.now() - t
            # Speed is an average since the last photo, so it describes the moment halfway between.
            # Send the position of that same moment; EKF2_EV_DELAY tells PX4 how old it is.
            step, dt = (self.nav.odometer - odo[1], t - odo[0]) if odo else (np.zeros(2), 0.2)
            odo = t, self.nav.odometer.copy()
            step = self.nav.w @ self.nav.scale * _turn(step, self.nav.w @ self.nav.yaw)
            v, xy = step / dt, self.nav.position - step / 2
            if shown is not None and np.hypot(*(xy - shown[1] - v * (t - shown[0]))) > JUMP_M:
                resets += 1
            shown = (t, xy)
            self.drone.send_position(xy, v, max(self.nav.std, MIN_STD_M), VEL_STD, resets)
            self.log.append((t, *self.nav.position, self.nav.std, delay))

    def _match(self) -> None:
        while self.running:
            try:
                job, img, R, h = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            start = time.time()
            result = self.matcher.match("", img, R, h, job.patch)
            self.results.put((job, result, time.time() - start))
