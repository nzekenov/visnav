"""Many-hypothesis Levenberg-Marquardt pose refinement (PiLoT v2, equations 1 to 9 and supplement II-C, II-D).

A pose is (R, t) with X_camera = R X_world + t; the camera looks along +z, x right, y down. World: metres east, north, up.
Shapes: B images, M hypotheses per image, N ground points per image. An increment is (translation, rotation), applied
in the camera frame: T <- exp(d) T.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def skew(v):
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*v.shape[:-1], 3, 3)


def exp_se3(d):
    u, w = d[..., :3], d[..., 3:]
    a2 = (w * w).sum(-1)[..., None, None] + 1e-16
    a, W = a2.sqrt(), skew(w)
    small = a < 1e-3
    s = torch.where(small, 1 - a2 / 6, a.sin() / a)
    c = torch.where(small, 0.5 - a2 / 24, (1 - a.cos()) / a2)
    v = torch.where(small, 1 / 6 - a2 / 120, (a - a.sin()) / (a2 * a))
    eye, W2 = torch.eye(3, device=d.device, dtype=d.dtype), W @ W
    return eye + s * W + c * W2, ((eye + c * W + v * W2) @ u[..., None])[..., 0]


def project(R, t, K, X):
    """X: B N 3, K: B 4 (fx fy cx cy). Returns pixels B M N 2 and camera points B M N 3."""
    Xc = torch.einsum("bmij,bnj->bmni", R, X) + t[:, :, None]
    z = Xc[..., 2:].clamp(min=0.1)
    return Xc[..., :2] / z * K[:, None, None, :2] + K[:, None, None, 2:], Xc


def sample(maps, px, stride):
    """Read B C H W maps at full-resolution pixels B M N 2. Pixel (0, 0) is the middle of the first pixel."""
    h, w = maps.shape[-2:]
    grid = (px + 0.5) / stride * 2 / torch.tensor([w, h], device=px.device, dtype=px.dtype) - 1
    return F.grid_sample(maps, grid, mode="bilinear", padding_mode="border", align_corners=False).permute(0, 2, 3, 1)


@dataclass
class Sensors:
    """gravity: B 3, direction of gravity in the camera. distance: B, metres along the camera axis to the ground."""

    gravity: torch.Tensor | None = None
    distance: torch.Tensor | None = None
    ground: object = None  # function (B M 2 east/north) -> (height, slope east, slope north), each B M
    gravity_std: float = 0.01  # rad
    distance_std: float = 2.0  # metres


@dataclass
class View:
    """The live picture at one pyramid level with what the ground points should look like in it."""

    features: torch.Tensor  # B C H W
    trust: torch.Tensor  # B 1 H W
    points: torch.Tensor  # B N 3
    target: torch.Tensor  # B N C, descriptors of the points on the map
    target_trust: torch.Tensor  # B N
    valid: torch.Tensor  # B N
    K: torch.Tensor  # B 4
    size: tuple  # width, height in pixels
    stride: int


def huber(r2, k):
    """Weight and cost of a squared residual."""
    r = (r2 + 1e-12).sqrt()
    w = torch.where(r <= k, torch.ones_like(r), k / r)
    return w, torch.where(r <= k, 0.5 * r2, k * (r - 0.5 * k))


def sensor_terms(R, t, s: Sensors, weight):
    """Gravity and range residuals (equations 3 to 6), in units of their expected error, scaled to the visual term."""
    B, M = R.shape[:2]
    H, g, cost = R.new_zeros(B, M, 6, 6), R.new_zeros(B, M, 6), R.new_zeros(B, M)

    def add(J, r, std):  # J: B M K 6, r: B M K
        nonlocal H, g, cost
        J, r = J / std, r / std
        w, c = huber((r * r).sum(-1), 2.0)  # a residual far too large is down-weighted
        w = w * weight
        H = H + w[..., None, None] * J.transpose(-1, -2) @ J
        g = g + w[..., None] * (J.transpose(-1, -2) @ r[..., None])[..., 0]
        cost = cost + c * weight

    if s.gravity is not None:
        down = -R[..., 2]  # R applied to (0, 0, -1)
        J = torch.cat([torch.zeros_like(R), -skew(down)], -1)
        add(J, down - s.gravity[:, None], s.gravity_std)
    if s.distance is not None:
        p = torch.zeros_like(t)
        p[..., 2] = s.distance[:, None]
        Rt = R.transpose(-1, -2)
        hit = (Rt @ (p - t)[..., None])[..., 0]
        z, dx, dy = s.ground(hit[..., :2])
        n = torch.stack([-dx, -dy, torch.ones_like(dx)], -1)[..., None, :]
        J = n @ Rt @ torch.cat([-torch.eye(3, device=R.device).expand_as(R), skew(p)], -1)
        add(J, (hit[..., 2] - z)[..., None], s.distance_std)
    return H, g, cost


def evaluate(R, t, v: View, sensors, prior_weight, k=0.3, derivatives=True):
    """Average cost per visible point, and the normal equations."""
    px, Xc = project(R, t, v.K, v.points)
    w, h = v.size
    seen = (Xc[..., 2] > 1) & (px[..., 0] > 1) & (px[..., 0] < w - 2) & (px[..., 1] > 1) & (px[..., 1] < h - 2)
    seen = seen & v.valid[:, None]
    f = sample(v.features, px, v.stride)
    r = f - v.target[:, None]
    trust = sample(v.trust, px, v.stride)[..., 0] * v.target_trust[:, None] * seen
    rob, c = huber((r * r).sum(-1), k)
    total = trust.sum(-1).clamp(min=1e-6)
    # A pose that sees only few of the points must not win by hiding the rest: they count as badly wrong.
    share = seen.sum(-1) / v.valid.sum(-1).clamp(min=1)[:, None]
    cost = (trust * c).sum(-1) / total + (0.7 - share).clamp(min=0)
    if not derivatives:
        if sensors is not None:
            cost = cost + sensor_terms(R, t, sensors, prior_weight)[2]
        return cost, None, None
    step = float(v.stride)
    e = px.new_tensor([[step, 0.0], [0.0, step]])
    G = torch.stack([(sample(v.features, px + e[i], v.stride) - sample(v.features, px - e[i], v.stride)) / (2 * step)
                     for i in (0, 1)], -1)  # fmt: skip  # B M N C 2
    x, y, z = Xc[..., 0], Xc[..., 1], Xc[..., 2].clamp(min=0.1)
    fx, fy = v.K[:, None, None, 0], v.K[:, None, None, 1]
    o = torch.zeros_like(x)
    P = torch.stack([fx / z, o, -fx * x / z**2, o, fy / z, -fy * y / z**2], -1).reshape(*x.shape, 2, 3)
    Jp = torch.cat([P, -P @ skew(Xc)], -1)  # B M N 2 6
    A = G.transpose(-1, -2) @ G
    b = (G.transpose(-1, -2) @ r[..., None])[..., 0]
    weight = trust * rob / total[..., None]
    H = torch.einsum("bmn,bmnki,bmnkl,bmnlj->bmij", weight, Jp, A, Jp)
    g = torch.einsum("bmn,bmnki,bmnk->bmi", weight, Jp, b)
    if sensors is not None:
        Hs, gs, cs = sensor_terms(R, t, sensors, prior_weight)
        H, g, cost = H + Hs, g + gs, cost + cs
    return cost, H, g


def step(R, t, H, g, damping):
    """Equation 8 and 9. Damping is relative to each unknown's own size: metres and radians are not comparable."""
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    A = H + torch.diag_embed(damping[..., None] * diag + 1e-7)
    s = (torch.diagonal(A, dim1=-2, dim2=-1) + 1e-12).rsqrt()
    A = A * s[..., None] * s[..., None, :]
    d = -s * torch.linalg.solve(A, s * g)
    limit = d.new_tensor([10.0, 10.0, 10.0, 0.2, 0.2, 0.2])
    d = limit * torch.tanh(d / limit)
    dR, dt = exp_se3(d)
    return dR @ R, (dR @ t[..., None])[..., 0] + dt


@torch.no_grad()
def refine(R, t, v: View, sensors=None, prior_weight=0.02, iterations=3):
    """LM where every hypothesis keeps its own damping and only accepts steps that lower its cost."""
    damping = torch.full(R.shape[:2], 1e-2, device=R.device)
    cost, H, g = evaluate(R, t, v, sensors, prior_weight)
    for i in range(iterations):
        R1, t1 = step(R, t, H, g, damping)
        c1, H1, g1 = evaluate(R1, t1, v, sensors, prior_weight, derivatives=i < iterations - 1)
        ok = c1 < cost
        damping = torch.where(ok, damping * 0.3, damping * 10).clamp(1e-5, 1e3)
        R, t, cost = torch.where(ok[..., None, None], R1, R), torch.where(ok[..., None], t1, t), torch.where(ok, c1, cost)
        if H1 is not None:
            H, g = torch.where(ok[..., None, None], H1, H), torch.where(ok[..., None], g1, g)
    return R, t, cost


def hypotheses(R, t, reach=10.0, spacing=2.0, turns=(1, 3, 5, 7, 9)):
    """One pose per image (B 3 3, B 3) -> shifts of +-10 m every 2 m times 10 turns = 1210 poses, plus the prior itself."""
    a = torch.arange(-reach, reach + 1e-3, spacing, device=R.device, dtype=R.dtype)
    yaw = torch.deg2rad(torch.tensor([s * k for k in turns for s in (-1, 1)], device=R.device, dtype=R.dtype))
    dx, dy, w = (q.reshape(-1) for q in torch.meshgrid(a, a, yaw, indexing="ij"))
    dx, dy, w = (torch.cat([q.new_zeros(1), q]) for q in (dx, dy, w))
    C = -(R.transpose(-1, -2) @ t[..., None])[..., 0]
    turn = exp_se3(torch.stack([*[torch.zeros_like(w)] * 5, w], -1))[0]  # about the vertical, in the world
    Rm = R[:, None] @ turn.transpose(-1, -2)
    Cm = C[:, None] + torch.stack([dx, dy, torch.zeros_like(dx)], -1)
    return Rm, -(Rm @ Cm[..., None])[..., 0]
