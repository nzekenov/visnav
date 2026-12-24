"""Plan a route on which the drone never flies too far without a map fix.

Between photo patches position error grows with distance. The planner takes the shortest route
through patch centres whose predicted error stays below a limit.
"""

import heapq
from itertools import pairwise

import numpy as np

DRIFT = 0.035  # error growth per metre without a fix: 95th percentile over 1 km, replay --no-map
FIX_STD_M = 3.0  # error right after a fix
STEP_M = 10.0
REACH_M = 40.0  # a patch this far from the track still fills enough of the 200 m view


def predicted_error(a, b, patches: np.ndarray, error: float) -> tuple[float, float]:
    """Fly straight from a to b starting with this error; return (final, largest) error."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    length = float(np.hypot(*(b - a)))
    n = max(1, int(np.ceil(length / STEP_M)))
    worst = error
    for p in a + (b - a) * (np.arange(1, n + 1) / n)[:, None]:
        error += DRIFT * length / n
        worst = max(worst, error)
        q = patches
        if ((p[0] > q[:, 0] - REACH_M) & (p[0] < q[:, 2] + REACH_M)
                & (p[1] > q[:, 1] - REACH_M) & (p[1] < q[:, 3] + REACH_M)).any():  # fmt: skip
            error = min(error, FIX_STD_M)
    return error, worst


def plan(start, goal, patches: np.ndarray, limit: float) -> list[int] | None:
    """Indices of the patches to fly over between start and goal, or None if no route is safe."""
    patches = np.asarray(patches, float)
    centers = np.column_stack([patches[:, [0, 2]].mean(1), patches[:, [1, 3]].mean(1)])
    nodes = np.vstack([centers, start, goal])
    s, g = len(patches), len(patches) + 1
    # A shorter way in with a larger error may be a dead end, so keep every non-dominated arrival.
    queue, best = [(0.0, FIX_STD_M, s, ())], {}
    while queue:
        dist, error, i, via = heapq.heappop(queue)
        if i == g:
            return list(via)
        if any(e <= error + 1e-9 for e in best.get(i, ())):
            continue
        best.setdefault(i, []).append(error)
        for j in range(len(nodes)):
            step = float(np.hypot(*(nodes[j] - nodes[i])))
            if j in (i, s) or j in via or (step < 1 and j != g):  # already there
                continue
            final, worst = predicted_error(nodes[i], nodes[j], patches, error)
            if worst <= limit:
                heapq.heappush(queue, (dist + step, final, j, via if j == g else (*via, j)))
    return None


def length(points) -> float:
    return float(sum(np.hypot(*(np.subtract(b, a))) for a, b in pairwise(points)))
