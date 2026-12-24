"""Fly a mission in the simulator and record it.

python -m visnav.fly --name with_gps
python -m visnav.fly --name gps_cut --cut-after 3     # lose GPS on reaching waypoint 3
"""

import argparse
import dataclasses
import json
import math
import queue
import shutil
import time

import numpy as np
from pymavlink import mavutil

from visnav import camera, scenario
from visnav.area import ASTANA, ROOT, Area
from visnav.simulator import Simulator

mav = mavutil.mavlink
MIN_IMU_COVERAGE = 0.995  # flights below this say nothing about the navigator
ROUTE = (
    "hospital_276", "fountain_106", "fountain_115", "shopping_mall_863",
    "fountain_900", "police_station_878", "construction_site_270",
)  # fmt: skip


class Drone:
    def __init__(self, instance: int = 0):
        self.id = instance + 1  # PX4 system id
        self.link = mavutil.mavlink_connection(f"udpin:127.0.0.1:{14550 + instance}", source_system=255)
        self.beat = 0.0
        self.pos = None  # PX4's own estimate: lat, lon, height above home, boot time
        self.mode, self.armed, self.landed, self.reached = "", False, None, -1
        self.events: list[dict] = []
        self.track: list[tuple] = []
        self.attitude: list[tuple] = []  # time, PX4 quaternion
        self.height: list[tuple] = []  # time, height above take-off
        self.vz = 0.0  # m/s down
        self.local: list[tuple] = []  # time, north, east in PX4's own local frame
        self.origin = np.zeros(2)  # PX4's local frame origin in the area's east/north metres
        self.clock = (0.0, 0.0)  # latest PX4 time and when it arrived
        self.out: queue.Queue = queue.Queue()  # messages from the navigator thread

    def poll(self, timeout: float = 0.2):
        """Handle one message and keep the ground-station heartbeat alive."""
        if time.time() - self.beat > 0.3:
            self.link.mav.heartbeat_send(mav.MAV_TYPE_GCS, mav.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self.beat = time.time()
        while not self.out.empty():
            self.link.mav.odometry_send(*self.out.get())
        m = self.link.recv_match(blocking=True, timeout=timeout)
        if m is None or m.get_srcSystem() != self.id:
            return None
        kind = m.get_type()
        if kind == "HEARTBEAT" and m.get_srcComponent() == 1:
            mode = mavutil.mode_string_v10(m)
            if mode != self.mode:
                self.log("mode", mode)
            self.mode = mode
            self.armed = bool(m.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
        elif kind == "GLOBAL_POSITION_INT":
            self.pos = (m.lat / 1e7, m.lon / 1e7, m.relative_alt / 1e3, m.time_boot_ms / 1e3)
            self.track.append(self.pos)
        elif kind == "ATTITUDE_QUATERNION":
            self.attitude.append((m.time_boot_ms / 1e3, m.q1, m.q2, m.q3, m.q4))
            self.clock = (m.time_boot_ms / 1e3, time.time())
        elif kind == "LOCAL_POSITION_NED":
            self.height.append((m.time_boot_ms / 1e3, -m.z))
            self.local.append((m.time_boot_ms / 1e3, m.x, m.y))
            self.vz = m.vz
        elif kind == "EXTENDED_SYS_STATE":
            self.landed = m.landed_state == mav.MAV_LANDED_STATE_ON_GROUND
        elif kind == "MISSION_ITEM_REACHED" and m.seq > self.reached:
            self.reached = m.seq
            self.log("reached", m.seq)
        elif kind == "STATUSTEXT":
            self.log("px4", m.text)
        return m

    def now(self) -> float:
        """PX4 time, assuming it runs at real-time speed since the last message."""
        return self.clock[0] + min(time.time() - self.clock[1], 0.2)

    def state_at(self, t: float, patience: float = 0.5):
        """PX4's attitude and height at time t; called from the navigator thread."""
        end = time.time() + patience
        while not (self.attitude and self.height and self.attitude[-1][0] >= t and self.height[-1][0] >= t):
            if time.time() > end:
                return None, 0.0
            time.sleep(0.003)
        att = camera.quaternion_at(t, np.array(self.attitude[-60:]))
        h = np.array(self.height[-60:])
        return att, float(np.interp(t, h[:, 0], h[:, 1]))

    def send_position(self, xy, v, std: float, vel_std: float, resets: int) -> None:
        """Queue an ODOMETRY message; xy and v are east/north."""
        nan = math.nan
        pose, twist = [0.0] * 21, [0.0] * 21
        pose[0] = pose[6] = std**2
        pose[11] = pose[15] = pose[18] = pose[20] = 1e4
        twist[0] = twist[6] = vel_std**2
        twist[11] = 100.0  # vertical speed is PX4's own, so give it no weight
        e, n = np.asarray(xy, float) - self.origin
        self.out.put((
            0, mav.MAV_FRAME_LOCAL_NED, mav.MAV_FRAME_LOCAL_NED, float(n), float(e), -self.height[-1][1],
            [nan] * 4, float(v[1]), float(v[0]), self.vz, nan, nan, nan, pose, twist,
            resets % 256, mav.MAV_ESTIMATOR_TYPE_VISION, 100,
        ))  # fmt: skip

    def position_now(self, area: Area) -> np.ndarray:
        """Latest PX4 position in east/north metres; also learns the local frame's origin."""
        lat, lon, _, t = self.pos
        xy = np.array(area.to_local(lat, lon), float)
        loc = np.array(self.local[-60:])
        self.origin = xy - [np.interp(t, loc[:, 0], loc[:, 2]), np.interp(t, loc[:, 0], loc[:, 1])]
        return xy

    def log(self, kind: str, value) -> None:
        t = self.pos[3] if self.pos else 0.0
        self.events.append({"t": t, "kind": kind, "value": value})
        print(f"  [{t:7.1f}s] {kind}: {value}", flush=True)

    def wait(self, test, timeout: float, what: str) -> None:
        end = time.time() + timeout
        while time.time() < end:
            self.poll()
            if test():
                return
        raise TimeoutError(f"timed out waiting for {what}")

    def command(self, cmd: int, *params: float, tries: int = 5) -> None:
        p = [*params, *[0.0] * (7 - len(params))]
        result = None
        for _ in range(tries):
            self.link.mav.command_long_send(self.id, 1, cmd, 0, *p)
            end = time.time() + 1.5
            while time.time() < end:
                m = self.poll()
                if m and m.get_type() == "COMMAND_ACK" and m.command == cmd:
                    result = m.result
                    if result == mav.MAV_RESULT_ACCEPTED:
                        return
                    time.sleep(0.5)
                    break
        raise RuntimeError(f"command {cmd} not accepted (result {result})")

    def set_param(self, name: str, value: float) -> None:
        """Set a PX4 parameter and check that it took effect."""
        self.link.mav.param_request_read_send(self.id, 1, name.encode(), -1)
        kind = None
        end = time.time() + 8
        while time.time() < end:
            m = self.poll()
            if not (m and m.get_type() == "PARAM_VALUE" and m.param_id == name):
                continue
            kind = m.param_type
            integer = kind != mav.MAV_PARAM_TYPE_REAL32
            raw = mavutil.struct.pack("<i", int(value)) if integer else mavutil.struct.pack("<f", value)
            wire = mavutil.struct.unpack("<f", raw)[0]
            now = mavutil.struct.pack("<f", m.param_value)
            if now == raw:
                return
            self.link.mav.param_set_send(self.id, 1, name.encode(), wire, kind)
        raise RuntimeError(f"could not set {name}")

    def upload(self, items: list[tuple]) -> None:
        """items: (command, param1, param2, lat, lon, height)"""
        self.link.mav.mission_count_send(self.id, 1, len(items), mav.MAV_MISSION_TYPE_MISSION)
        end = time.time() + 15
        while time.time() < end:
            m = self.poll()
            if not m:
                continue
            if m.get_type() in ("MISSION_REQUEST", "MISSION_REQUEST_INT"):
                cmd, p1, p2, lat, lon, alt = items[m.seq]
                rtl = cmd == mav.MAV_CMD_NAV_RETURN_TO_LAUNCH
                frame = mav.MAV_FRAME_MISSION if rtl else mav.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT
                self.link.mav.mission_item_int_send(
                    self.id, 1, m.seq, frame, cmd, int(m.seq == 0), 1, p1, p2, 0, math.nan,
                    round(lat * 1e7), round(lon * 1e7), alt, mav.MAV_MISSION_TYPE_MISSION,
                )  # fmt: skip
            elif m.get_type() == "MISSION_ACK":
                if m.type != mav.MAV_MISSION_ACCEPTED:
                    raise RuntimeError(f"mission rejected ({m.type})")
                return
        raise TimeoutError("mission upload")


def imu_coverage(ulog) -> float:
    """Share of the flight covered by the motion samples PX4 received.

    An overloaded computer makes the simulator drop samples, which silently ruins PX4's heading.
    """
    from pyulog import ULog

    d = ULog(str(ulog), ["sensor_combined"]).data_list[0].data
    return float(d["gyro_integral_dt"].sum() / (d["timestamp"][-1] - d["timestamp"][0]))


def mission(area: Area, height: float, route=ROUTE) -> list[tuple]:
    """route: names of photo patches, or points in east/north metres."""
    centers = {p.site: p.center for p in area.patches(area.map_date)}
    home = (area.home_lat, area.home_lon)
    items = [(mav.MAV_CMD_NAV_TAKEOFF, 0, 0, *home, height)]
    for stop in route:
        lat, lon = area.to_latlon(*(centers[stop] if isinstance(stop, str) else stop))
        items.append((mav.MAV_CMD_NAV_WAYPOINT, 0, 15, float(lat), float(lon), height))
    items.append((mav.MAV_CMD_NAV_RETURN_TO_LAUNCH, 0, 0, 0, 0, 0))
    return items


def fly(area: Area, name: str, height: float, cut_after: int | None, speed: float, limit: float,
        route=ROUTE, wind=(0.0, 0.0), extra: dict | None = None,
        instance: int = 0, make_pilot=None, end_at: int | None = None):  # fmt: skip
    run = ROOT / "runs" / name
    if run.exists():
        shutil.rmtree(run)
    meta = {"height": height, "cut_after": cut_after, "outcome": "unknown", **(extra or {})}
    d = Drone(instance)
    pilot = make_pilot(d, run) if make_pilot else None
    with Simulator(area, run, speed, wind, instance, pilot and pilot.PX4_PARAMS) as sim:
        try:
            d.wait(lambda: d.mode, 90, "PX4")
            d.wait(lambda: d.pos and d.pos[0] != 0, 60, "a GPS position")
            sim.record()
            for msg, hz in ((mav.MAVLINK_MSG_ID_ATTITUDE_QUATERNION, 50), (mav.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 20)):
                d.command(mav.MAV_CMD_SET_MESSAGE_INTERVAL, msg, 1e6 / hz)
            d.set_param("MPC_XY_CRUISE", 12.0)
            d.set_param("RTL_RETURN_ALT", height)
            if pilot:
                # Between photo patches the uncertainty honestly grows; do not abort the flight for it.
                d.set_param("COM_POS_FS_EPH", 100.0)
            d.upload(mission(area, height, route))
            time.sleep(1)
            d.command(mav.MAV_CMD_DO_SET_MODE, 1, 4, 4, tries=20)  # auto, mission
            d.command(mav.MAV_CMD_COMPONENT_ARM_DISARM, 1, tries=20)
            d.log("armed", True)
            d.wait(lambda: d.pos[2] > 5, 60, "takeoff")
            cut = False
            end = time.time() + limit
            while time.time() < end:
                d.poll()
                if cut_after is not None and not cut and d.reached >= cut_after:
                    d.set_param("EKF2_GPS_CTRL", 0)
                    d.log("gps_cut", True)
                    cut = True
                    if pilot:
                        xy = d.position_now(area)
                        pilot.start(d.pos[3], xy)
                if pilot and pilot.error:
                    raise RuntimeError("navigator stopped") from pilot.error
                if end_at is not None and d.reached >= end_at:
                    meta["outcome"] = "reached goal"
                    break
                if d.landed and d.pos[2] < 5 or not d.armed:
                    meta["outcome"] = "landed"
                    break
            else:
                meta["outcome"] = "still flying at time limit"
        except Exception as e:
            meta["outcome"] = f"error: {e}"
            raise
        finally:
            if pilot:
                pilot.stop()
                np.savez(run / "navigator.npz", track=np.array(pilot.log), matches=np.array(pilot.match_log))
            meta.update(events=d.events, track=d.track)
            np.savez(run / "telemetry.npz", attitude=np.array(d.attitude), height=np.array(d.height))
            (run / "flight.json").write_text(json.dumps(meta))
            d.link.close()
    # The log is copied out when the simulator closes, so this comes last.
    meta["imu_coverage"] = imu_coverage(run / "px4.ulg")
    (run / "flight.json").write_text(json.dumps(meta))
    if meta["imu_coverage"] < MIN_IMU_COVERAGE:
        print(f"INVALID: the simulator lost motion samples (coverage {meta['imu_coverage']:.4f})")
    print(meta["outcome"], "->", run)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name")
    p.add_argument("--seed", type=int, help="fly a random scenario with GPS, to record it")
    p.add_argument("--navigator", choices=("map", "odometry", "none"),
                   help="with --seed: cut GPS as the scenario says and fly on with this")  # fmt: skip
    p.add_argument("--points", help="with --seed: replace the route by 'x,y;x,y;...' in metres, cut GPS "
                   "at the first point and stop at the last")  # fmt: skip
    p.add_argument("--instance", type=int, default=0, help="for parallel simulators")
    p.add_argument("--height", type=float, default=120.0)
    p.add_argument("--cut-after", type=int, help="stop at which GPS is lost; overrides the scenario")
    p.add_argument("--speed", type=float, default=1.0, help="above 1, watch the reported IMU coverage")
    p.add_argument("--limit", type=float, default=900.0, help="wall-clock seconds in the air")
    a = p.parse_args()
    if a.seed is not None:
        sc, end_at = scenario.make(a.seed), None
        if a.cut_after:
            sc = dataclasses.replace(sc, cut_after=a.cut_after)
        if a.points:
            points = tuple(tuple(float(v) for v in s.split(",")) for s in a.points.split(";"))
            sc, end_at = dataclasses.replace(sc, route=points, cut_after=1), len(points)
        name, cut, make_pilot = a.name or f"rec_{a.seed:03d}", None, None
        if a.navigator:
            name, cut = a.name or f"live_{a.navigator}_{a.seed:03d}", sc.cut_after
        if a.navigator in ("map", "odometry"):
            from visnav.live import LiveNavigator

            def make_pilot(drone, run):
                return LiveNavigator(drone, run, sc, a.navigator == "map")

        fly(ASTANA, name, a.height, cut, a.speed, a.limit, sc.route, sc.wind,
            {"scenario": sc.to_dict(), "navigator": a.navigator, "speed": a.speed}, a.instance, make_pilot, end_at)  # fmt: skip
        raise SystemExit
    fly(ASTANA, a.name, a.height, a.cut_after, a.speed, a.limit, instance=a.instance)
