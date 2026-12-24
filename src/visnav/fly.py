"""Fly a mission in the simulator and record it.

python -m visnav.fly --name with_gps
python -m visnav.fly --name gps_cut --cut-after 3     # lose GPS on reaching waypoint 3
"""

import argparse
import json
import math
import shutil
import time

from pymavlink import mavutil

from visnav.area import ASTANA, ROOT, Area
from visnav.simulator import Simulator

mav = mavutil.mavlink
ROUTE = (
    "hospital_276", "fountain_106", "fountain_115", "shopping_mall_863",
    "fountain_900", "police_station_878", "construction_site_270",
)  # fmt: skip


class Drone:
    def __init__(self, port: int = 14550):
        self.link = mavutil.mavlink_connection(f"udpin:0.0.0.0:{port}", source_system=255)
        self.beat = 0.0
        self.pos = None  # PX4's own estimate: lat, lon, height above home, boot time
        self.mode, self.armed, self.landed, self.reached = "", False, None, -1
        self.events: list[dict] = []
        self.track: list[tuple] = []

    def poll(self, timeout: float = 0.2):
        """Handle one message and keep the ground-station heartbeat alive."""
        if time.time() - self.beat > 0.3:
            self.link.mav.heartbeat_send(mav.MAV_TYPE_GCS, mav.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            self.beat = time.time()
        m = self.link.recv_match(blocking=True, timeout=timeout)
        if m is None or m.get_srcSystem() != 1:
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
        elif kind == "EXTENDED_SYS_STATE":
            self.landed = m.landed_state == mav.MAV_LANDED_STATE_ON_GROUND
        elif kind == "MISSION_ITEM_REACHED" and m.seq > self.reached:
            self.reached = m.seq
            self.log("reached", m.seq)
        elif kind == "STATUSTEXT":
            self.log("px4", m.text)
        return m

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
            self.link.mav.command_long_send(1, 1, cmd, 0, *p)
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
        self.link.mav.param_request_read_send(1, 1, name.encode(), -1)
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
            self.link.mav.param_set_send(1, 1, name.encode(), wire, kind)
        raise RuntimeError(f"could not set {name}")

    def upload(self, items: list[tuple]) -> None:
        """items: (command, param1, param2, lat, lon, height)"""
        self.link.mav.mission_count_send(1, 1, len(items), mav.MAV_MISSION_TYPE_MISSION)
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
                    1, 1, m.seq, frame, cmd, int(m.seq == 0), 1, p1, p2, 0, math.nan,
                    round(lat * 1e7), round(lon * 1e7), alt, mav.MAV_MISSION_TYPE_MISSION,
                )  # fmt: skip
            elif m.get_type() == "MISSION_ACK":
                if m.type != mav.MAV_MISSION_ACCEPTED:
                    raise RuntimeError(f"mission rejected ({m.type})")
                return
        raise TimeoutError("mission upload")


def mission(area: Area, height: float) -> list[tuple]:
    centers = {p.site: p.center for p in area.patches(area.map_date)}
    home = (area.home_lat, area.home_lon)
    items = [(mav.MAV_CMD_NAV_TAKEOFF, 0, 0, *home, height)]
    for site in ROUTE:
        lat, lon = area.to_latlon(*centers[site])
        items.append((mav.MAV_CMD_NAV_WAYPOINT, 0, 15, float(lat), float(lon), height))
    items.append((mav.MAV_CMD_NAV_RETURN_TO_LAUNCH, 0, 0, 0, 0, 0))
    return items


def fly(area: Area, name: str, height: float, cut_after: int | None, speed: float, limit: float):
    run = ROOT / "runs" / name
    if run.exists():
        shutil.rmtree(run)
    meta = {"height": height, "cut_after": cut_after, "outcome": "unknown"}
    with Simulator(area, run, speed) as sim:
        d = Drone()
        try:
            d.wait(lambda: d.mode, 90, "PX4")
            d.wait(lambda: d.pos and d.pos[0] != 0, 60, "a GPS position")
            sim.record()
            d.set_param("MPC_XY_CRUISE", 12.0)
            d.set_param("RTL_RETURN_ALT", height)
            d.upload(mission(area, height))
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
                if d.landed and d.pos[2] < 5 or not d.armed:
                    meta["outcome"] = "landed"
                    break
            else:
                meta["outcome"] = "still flying at time limit"
        except Exception as e:
            meta["outcome"] = f"error: {e}"
            raise
        finally:
            meta.update(events=d.events, track=d.track)
            (run / "flight.json").write_text(json.dumps(meta))
            d.link.close()
    print(meta["outcome"], "->", run)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--height", type=float, default=120.0)
    p.add_argument("--cut-after", type=int)
    p.add_argument("--speed", type=float, default=4.0)
    p.add_argument("--limit", type=float, default=240.0, help="wall-clock seconds in the air")
    a = p.parse_args()
    fly(ASTANA, a.name, a.height, a.cut_after, a.speed, a.limit)
