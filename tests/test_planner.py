import numpy as np

from visnav.planner import plan, predicted_error

BOX = np.array([-50.0, -50, 50, 50])


def at(x, y):
    return BOX + [x, y, x, y]


def test_error_grows_and_a_patch_resets_it():
    far = np.array([at(0, 5000)])
    final, worst = predicted_error((0, 0), (1000, 0), far, 3.0)
    assert np.isclose(final, 33) and np.isclose(worst, 33)
    final, worst = predicted_error((0, 0), (1000, 0), np.array([at(500, 0)]), 3.0)
    assert final < 20 and worst < 20


def test_goes_direct_when_that_is_safe_and_detours_when_it_is_not():
    patches = np.array([at(1000, 600)])
    assert plan((0, 0), (2000, 0), patches, limit=80) == []
    assert plan((0, 0), (2000, 0), patches, limit=45) == [0]
    assert plan((0, 0), (2000, 0), patches, limit=20) is None


def test_takes_the_shorter_of_two_safe_detours():
    patches = np.array([at(1000, 900), at(1000, -500)])
    assert plan((0, 0), (2000, 0), patches, limit=45) == [1]
