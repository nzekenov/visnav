"""Checks of the solver on made-up scenes with a known answer. Run: pytest experiments/09_pilot/test_solver.py"""

import math

import torch
from solver import Sensors, View, evaluate, exp_se3, hypotheses, project, refine, sample

torch.set_num_threads(4)
SIDE = 256


def hills(xy):
    x, y = xy[..., 0] / 25, xy[..., 1] / 30
    return 6 * x.sin() * y.cos(), 6 / 25 * x.cos() * y.cos(), -6 / 30 * x.sin() * y.sin()


def camera(yaw=0.3, pitch=0.35, roll=0.1, at=(3.0, -5.0, 100.0)):
    """Looking down, then tilted."""
    down = torch.tensor([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=torch.float64)
    R = exp_se3(torch.tensor([0, 0, 0, pitch, roll, yaw], dtype=torch.float64))[0] @ down
    return R, -R @ torch.tensor(at, dtype=torch.float64)


def scene(n=400, seed=0):
    """A smooth pattern painted on the hills, seen by the true camera."""
    g = torch.Generator().manual_seed(seed)
    R, t = camera()
    K = torch.tensor([[SIDE * 0.8, SIDE * 0.8, SIDE / 2 - 0.5, SIDE / 2 - 0.5]], dtype=torch.float64)
    waves = torch.randn(12, 2, generator=g, dtype=torch.float64) * 0.09
    phase = torch.rand(12, generator=g, dtype=torch.float64) * 6.28
    paint = lambda xy: torch.nn.functional.normalize((xy @ waves.T + phase).sin(), dim=-1)
    # What each pixel sees: walk along its ray until it meets the ground.
    v, u = torch.meshgrid(*[torch.arange(SIDE, dtype=torch.float64)] * 2, indexing="ij")
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[0, 3]) / K[0, 1], torch.ones_like(u)], -1) @ R
    C, s = -R.T @ t, 100.0
    s = torch.full_like(u, s)
    for _ in range(60):
        p = C + s[..., None] * ray
        s = s + (p[..., 2] - hills(p[..., :2])[0]) / -ray[..., 2]
    picture = paint((C + s[..., None] * ray)[..., :2]).permute(2, 0, 1)[None]
    xy = torch.rand(n, 2, generator=g, dtype=torch.float64) * 130 - 65 + C[:2]
    X = torch.cat([xy, hills(xy)[0][:, None]], -1)
    one = torch.ones(1, n, dtype=torch.float64)
    px = project(R[None, None], t[None, None], K, X[None])[0]
    keep = ((px > 2) & (px < SIDE - 3)).all(-1)[:, 0]
    view = View(picture, torch.ones(1, 1, SIDE, SIDE, dtype=torch.float64), X[None], paint(xy)[None], one, keep, K, (SIDE, SIDE), 1)
    distance = -(R @ (C - torch.tensor([0, 0, 0.0], dtype=torch.float64)))  # not used
    centre = C + s[SIDE // 2, SIDE // 2] * R.T @ torch.tensor([0, 0, 1.0], dtype=torch.float64)
    del distance
    sensors = Sensors(-R[:, 2][None], (centre - C).norm()[None], hills)
    return R, t, view, sensors


def error(R, t, R1, t1):
    C, C1 = -R.T @ t, -(R1.transpose(-1, -2) @ t1[..., None])[..., 0]
    turn = ((torch.einsum("ij,...ij->...", R, R1) - 1) / 2).clamp(-1, 1).acos()
    return (C1 - C).norm(dim=-1), torch.rad2deg(turn)


def test_picture_and_points_agree():
    R, t, v, _ = scene()
    f = sample(v.features, project(R[None, None], t[None, None], v.K, v.points)[0], 1)[0, 0]
    assert ((f - v.target[0]).norm(dim=-1)[v.valid[0]]).max() < 0.02


def test_derivatives():
    """The gradient used by the solver is the slope of the cost it reports, for picture and sensors alike."""
    R, t, v, s = scene()
    d0 = torch.tensor([0.6, -0.4, 0.8, 0.006, -0.004, 0.01], dtype=torch.float64)
    dR, dt = exp_se3(d0)
    R1, t1 = (dR @ R)[None, None], (dR @ t + dt)[None, None]
    for sensors in (None, s):
        _, _, g = evaluate(R1, t1, v, sensors, 0.02, k=100.0)
        for i in range(6):
            h, c = 1e-3 if i < 3 else 1e-5, []
            for sign in (1, -1):
                e = torch.zeros(6, dtype=torch.float64)
                e[i] = sign * h
                eR, et = exp_se3(e)
                c.append(evaluate(eR @ R1, (eR @ t1[..., None])[..., 0] + et, v, sensors, 0.02, k=100.0, derivatives=False)[0])
            slope = float((c[0] - c[1]) / (2 * h))
            assert abs(slope - float(g[0, 0, i])) < 0.05 * abs(slope) + 2e-3 * float(g.abs().max()), (i, slope, float(g[0, 0, i]))


def test_hypotheses():
    R, t = camera()
    Rm, tm = hypotheses(R[None], t[None])
    assert Rm.shape[1] == 1211  # 11 x 11 shifts x 10 turns, as in the paper, plus the prior itself
    move, turn = error(R, t, Rm[0], tm[0])
    assert move[0] < 1e-9 and abs(float(move.max()) - 10 * math.sqrt(2)) < 1e-6 and abs(float(turn.max()) - 9) < 1e-3


def test_finds_the_pose_again():
    R, t, v, s = scene()
    g = torch.Generator().manual_seed(1)
    for _ in range(6):
        off = torch.randn(3, generator=g, dtype=torch.float64)
        C = -R.T @ t + torch.stack([off[0] * 6, off[1] * 6, off[2] * 2])
        w = torch.randn(3, generator=g, dtype=torch.float64) * torch.tensor([0.02, 0.02, 0.07], dtype=torch.float64)
        R0 = exp_se3(torch.cat([torch.zeros(3, dtype=torch.float64), w]))[0] @ R
        Rm, tm = hypotheses(R0[None], (-R0 @ C)[None])
        Rm, tm, cost = refine(Rm, tm, v, s, iterations=3)
        best = cost[0].topk(128, largest=False).indices
        Rm, tm, cost = refine(Rm[:, best], tm[:, best], v, s, iterations=6)
        move, turn = error(R, t, Rm[0, cost[0].argmin()], tm[0, cost[0].argmin()])
        assert move < 0.3 and turn < 0.3, (off, float(move), float(turn))
