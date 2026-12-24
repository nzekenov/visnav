import numpy as np
import pytest
from pyproj import Geod
from shapely.geometry import Polygon

from visnav.area import ASTANA
from visnav.build_world import GSD, Canvas, Mesh, building_height

needs_data = pytest.mark.skipif(not (ASTANA.dir / "fmow").exists(), reason="photos not downloaded")


def test_local_frame_is_metric_and_reversible():
    lat, lon = ASTANA.to_latlon(1500.0, 900.0)
    assert np.allclose(ASTANA.to_local(lat, lon), (1500, 900), atol=1e-6)
    _, _, dist = Geod(ellps="WGS84").inv(ASTANA.home_lon, ASTANA.home_lat, lon, lat)
    assert dist == pytest.approx(np.hypot(1500, 900), abs=0.01)


def test_canvas_pixel_matches_local_metres():
    cv = Canvas(ASTANA)
    # Centre of the pixel in column 40, row 12.
    x, y = ASTANA.west + 40.5 * GSD, ASTANA.north - 12.5 * GSD
    assert (cv.px([[x, y]]) == [[40 * 16, 12 * 16]]).all()


def test_building_mesh_faces_up_and_has_right_area():
    mesh = Mesh(ASTANA, 2, 2)
    shape = Polygon([(0, 0), (20, 0), (20, 10), (0, 10)], [[(5, 3), (10, 3), (10, 6), (5, 6)]])
    mesh.building(shape, 12.0)
    v, f = mesh.v[0], mesh.f[0]
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    assert (cross[:, 2] > 0).all()
    assert cross[:, 2].sum() / 2 == pytest.approx(shape.area)
    assert (v[:, 2] == 12).all()


def test_mapped_height_wins_over_guess():
    assert building_height({"building": "yes", "building:levels": "10"}, 50) == pytest.approx(32)
    assert building_height({"building": "yes", "height": "41 m"}, 50) == 41
    assert building_height({"building": "yes", "height": "tall"}, 50) == 5


@needs_data
def test_both_dates_cover_the_same_sites():
    a = {p.site: p.center for p in ASTANA.patches(ASTANA.world_date)}
    b = {p.site: p.center for p in ASTANA.patches(ASTANA.map_date)}
    assert a.keys() == b.keys() and len(a) == 8
    assert all(np.hypot(*np.subtract(a[k], b[k])) < 3 for k in a)


@pytest.mark.skipif(not (ASTANA.dir / "map.npz").exists(), reason="map not built")
def test_onboard_map_holds_only_real_photos():
    """The generated ground must never leak into the map."""
    m = np.load(ASTANA.dir / "map.npz")
    allowed = np.zeros(m["mask"].shape, bool)
    for x0, y0, x1, y1 in m["patches"]:
        r = slice(int((ASTANA.north - y1) / GSD), int(np.ceil((ASTANA.north - y0) / GSD)))
        allowed[r, int((x0 - ASTANA.west) / GSD) : int(np.ceil((x1 - ASTANA.west) / GSD))] = True
    assert not m["mask"][~allowed].any()
    assert not m["bgr"][m["mask"] == 0].any()
