import numpy as np
import pytest
from pymavlink import mavutil

from visnav import fly
from visnav.area import ASTANA
from visnav.navigator import Navigator

needs_data = pytest.mark.skipif(not (ASTANA.dir / "fmow").exists(), reason="photos not downloaded")


@needs_data
def test_mission_takes_patch_names_or_points():
    mav = mavutil.mavlink
    items = fly.mission(ASTANA, 120.0, [(1000.0, -500.0), "fountain_106"])
    assert [i[0] for i in items] == [
        mav.MAV_CMD_NAV_TAKEOFF, mav.MAV_CMD_NAV_WAYPOINT, mav.MAV_CMD_NAV_WAYPOINT,
        mav.MAV_CMD_NAV_RETURN_TO_LAUNCH,
    ]  # fmt: skip
    x, y = ASTANA.to_local(items[1][3], items[1][4])
    assert np.allclose([x, y], [1000, -500], atol=0.01)


def test_position_message_is_in_px4s_frame_and_order():
    d = fly.Drone.__new__(fly.Drone)
    d.out, d.origin, d.height, d.vz = fly.queue.Queue(), np.array([10.0, 20.0]), [(1.0, 50.0)], 0.5
    d.send_position([110.0, 220.0], [3.0, 4.0], 5.0, 2.0, 257)
    m = d.out.get()
    assert m[3:6] == (200.0, 100.0, -50.0)  # north, east, down from PX4's own origin
    assert m[7:10] == (4.0, 3.0, 0.5)
    assert m[13][0] == m[13][6] == 25 and m[14][0] == m[14][6] == 4
    assert m[15] == 1  # the reset counter is one byte


def test_blind_near_the_ground_means_standing_still():
    nav = Navigator(np.zeros((1, 4)), (0, 0), 0.1)
    black = np.zeros((480, 640), np.uint8)
    nav.v = np.array([5.0, 0.0])
    nav.on_frame(0.0, black, np.eye(3), 2.0)
    nav.on_frame(0.2, black, np.eye(3), 1.0)
    assert np.allclose(nav.velocity, 0) and np.hypot(*nav.position) < 0.5


def test_blind_in_the_air_keeps_moving_and_admits_more_error():
    nav = Navigator(np.zeros((1, 4)), (0, 0), 0.1)
    black = np.zeros((480, 640), np.uint8)
    nav.v = np.array([10.0, 0.0])
    before = nav.std
    for i in range(6):
        nav.on_frame(0.2 * i, black, np.eye(3), 100.0)
    assert 9 < nav.position[0] < 11 and nav.std > before
