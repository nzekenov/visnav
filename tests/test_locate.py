import numpy as np
from rasterio.transform import from_origin

from visnav import locate


def test_view_is_turned_north_up_at_the_right_scale():
    img = np.full((300, 400, 3), 90, np.uint8)
    img[:60] = 255  # the photo's top looks east
    view = locate.view_of(img, width_m=100, heading=90)
    n = view.shape[0]
    assert n == round(locate.VIEW_M / locate.GSD)
    ys, xs = np.nonzero(view[..., 0] > 200)
    assert xs.mean() > n * 0.6 and abs(ys.mean() - n / 2) < 2
    assert abs((ys.max() - ys.min() + 1) * locate.GSD - 100) < 1


def test_pixel_size_of_a_web_mercator_map_is_in_true_metres():
    north = 6655000  # about 51 degrees north, where web mercator stretches by 1.59
    metres = locate._pixel_metres(3857, from_origin(7950000, north, 1, 1), (100, 100, 3))
    assert np.allclose(metres, np.cos(np.radians(51.2)), atol=0.01)
