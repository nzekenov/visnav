import itertools

import numpy as np

from visnav.evaluate import judge, wilson

STOPS = np.array([[1000.0, 0], [1000, 1000]])


def _flight(offset, end=(0, 0)):
    """Fly over both stops and home; PX4 believes it is `offset` metres away from the truth."""
    pts = np.array([[0.0, 0], [1000, 0], [1000, 1000], [0, 0]])
    legs = [np.linspace(a, b, 200, endpoint=False) for a, b in itertools.pairwise(pts)]
    est = np.vstack([*legs, pts[-1:]])
    t = np.arange(len(est), dtype=float)
    true = np.column_stack([t, est + offset, np.full(len(t), 120.0)])
    true = np.vstack([true, [t[-1] + 1, *end, 0]])
    return true, np.column_stack([t, est])


def test_accurate_flight_succeeds():
    r = judge(*_flight((5, 0)), STOPS, cut=10)
    assert r["success"] and r["missed"] == 0 and r["stop_errors_m"] == [5, 5]


def test_large_error_wrong_landing_or_missed_stop_fail():
    assert not judge(*_flight((30, 0)), STOPS, cut=10)["success"]
    assert not judge(*_flight((5, 0), end=(40, 0)), STOPS, cut=10)["success"]
    r = judge(*_flight((5, 0)), np.array([[1000.0, 0], [3000, 3000]]), cut=10)
    assert r["missed"] == 1 and not r["success"]


def test_wilson_interval_matches_published_value():
    lo, hi = wilson(10, 10)
    assert abs(lo - 0.722) < 0.001 and hi == 1.0
