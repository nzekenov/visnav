import numpy as np

from visnav.planner import DRIFT, FIX_STD_M, plan, predicted_error

BOX = np.array([-50.0, -50, 50, 50])


def at(x, y):
    return BOX + [x, y, x, y]


def test_error_grows_and_a_patch_resets_it():
    far = np.array([at(0, 5000)])
    final, worst = predicted_error((0, 0), (1000, 0), far, FIX_STD_M)
    assert np.isclose(final, FIX_STD_M + 1000 * DRIFT) and np.isclose(worst, final)
    final, worst = predicted_error((0, 0), (1000, 0), np.array([at(500, 0)]), FIX_STD_M)
    assert final < 25 and worst < 25


def test_goes_direct_when_that_is_safe_and_detours_when_it_is_not():
    patches = np.array([at(1000, 600)])
    assert plan((0, 0), (2000, 0), patches, limit=80) == []
    assert plan((0, 0), (2000, 0), patches, limit=45) == [0]
    assert plan((0, 0), (2000, 0), patches, limit=20) is None


def test_takes_the_shorter_of_two_safe_detours():
    patches = np.array([at(1000, 900), at(1000, -500)])
    assert plan((0, 0), (2000, 0), patches, limit=45) == [1]
