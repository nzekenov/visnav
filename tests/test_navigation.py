import cv2
import numpy as np
import pytest

from visnav import camera, scenario
from visnav.area import ASTANA
from visnav.navigator import Job, Navigator

needs_data = pytest.mark.skipif(not (ASTANA.dir / "fmow").exists(), reason="photos not downloaded")
PATCHES = np.array([[-150.0, -150, 150, 150], [1000, 0, 1300, 300]])


def test_pixels_and_ground_are_inverse():
    R = camera.euler((3, -5, 70))
    px = np.array([[100.0, 80], [640, 480], [1200, 900]])
    ground = camera.pixels_to_ground(px, R, 120)
    assert np.allclose(camera.ground_to_pixels(ground, R, 120), px)


def test_image_up_is_forward_and_right_is_right():
    level = np.eye(3)  # facing east
    up, right = camera.pixels_to_ground(np.array([[640.0, 100], [1200, 480]]), level, 100)
    assert up[0] > 0 and abs(up[1]) < 1e-9
    assert right[1] < 0 and abs(right[0]) < 1e-9


def test_px4_quaternion_conversion():
    # Heading north, level: PX4's identity quaternion. Forward must be +north in our frame.
    assert np.allclose(camera.px4_rotation([1, 0, 0, 0]) @ [1, 0, 0], [0, 1, 0])
    # Nose up 10 degrees must tilt the forward axis upwards.
    a = np.radians(10) / 2
    assert (camera.px4_rotation([np.cos(a), 0, np.sin(a), 0]) @ [1, 0, 0])[2] > 0.1


def test_attitude_is_interpolated_between_samples_even_across_a_sign_flip():
    half = np.radians(10)
    rows = np.array([[0.0, 1, 0, 0, 0], [0.02, -np.cos(half), 0, 0, -np.sin(half)]])
    q = camera.quaternion_at(0.01, rows)
    q = q / np.linalg.norm(q)
    assert np.isclose(2 * np.degrees(np.arctan2(q[3], q[0])), 10, atol=0.01)


def _fly(nav, steps=60, speed=10.0, height=120.0):
    """Render a textured ground under a drone flying north-east; return true displacement."""
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (2400, 2400), np.uint8).astype(np.float32), (0, 0), 3)
    tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    gsd = 0.25
    pos = np.zeros(2)
    for i in range(steps):
        pos = np.array([1.0, 1.0]) / np.sqrt(2) * speed * 0.2 * i
        R = camera.euler((4 * np.sin(i / 5), 6 * np.cos(i / 7), 20))
        corners = np.float32([[0, 0], [1280, 0], [1280, 960], [0, 960]])
        g = camera.pixels_to_ground(corners, R, height) + pos
        src = np.float32(np.column_stack([1200 + g[:, 0] / gsd, 1200 - g[:, 1] / gsd]))
        M = cv2.getPerspectiveTransform(np.float32(corners / 2), src)
        img = cv2.warpPerspective(tex, M, (640, 480), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP)
        nav.on_frame(i * 0.2, img, R, height)
    return pos


def test_odometry_follows_true_motion_despite_tilting():
    nav = Navigator(PATCHES, (0, 0), 0.1)
    true = _fly(nav)
    assert np.hypot(*true) > 100
    assert np.hypot(*(nav.odometer - true)) < 0.02 * np.hypot(*true)
    assert np.hypot(*nav.velocity) == pytest.approx(10, abs=0.7)


def _points(true_xy, n=200, seed=0):
    a = np.random.default_rng(seed).uniform(-90, 90, (n, 2)).astype(np.float32)
    return a, (a + np.float32(true_xy)), np.ones(n, np.float32)


def test_repeated_fixes_recover_a_lost_filter():
    nav = Navigator(PATCHES, (0, 0), 1.0)
    for i in range(4):
        assert nav.on_match(Job(i, 0, nav.odometer.copy()), *_points((80, -60), seed=i))
    assert np.hypot(*(nav.position - (80, -60))) < 5


def test_random_matches_are_rejected():
    nav = Navigator(PATCHES, (0, 0), 5.0)
    rng = np.random.default_rng(1)
    a, b = rng.uniform(-90, 90, (2, 500, 2)).astype(np.float32)
    assert not nav.on_match(Job(0, 0, nav.odometer.copy()), a, b, np.ones(500, np.float32))


def test_no_match_requested_far_from_patches():
    assert Navigator(PATCHES, (600, 900), 5.0).next_job(100, 120, 200) is None
    assert Navigator(PATCHES, (1150, 150), 5.0).next_job(100, 120, 200).patch == 1


@needs_data
def test_scenarios_repeat_and_sets_do_not_overlap():
    assert scenario.make(101) == scenario.make(101)
    assert not set(scenario.DEV_SEEDS) & set(scenario.HELD_OUT_SEEDS)
