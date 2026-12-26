"""Follow the recorded flights over the mapped places with PiLoT v2, five frames a second, by the paper's own rules.

Each pass over a mapped photo starts about 5 m off. From then on every frame starts from the previous answer. If the
answer is more than 20 m or 20 degrees wrong, the next frame starts from the true pose again and that is counted.
The camera sees the place in May, the map shows it in September. Heading, tilt and height come from the drone's own
sensors, with this project's usual errors; there is no laser, so barometric height stands in for the measured range.
The ground is flat here, so this does not test the use of heights.

RoMa v2's recorded answers for the same frames are shown for comparison. It searches the whole photo without a start.

Usage: fly.py WEIGHTS [--no-sensors] [--one] [--blind] [--free] [--rescue]
--one: only the prior itself, no other starting poses. --blind: ignore the camera and keep the last position, the floor.
--free: never restart from the true pose, as in a real flight. --rescue: the same, but at most once a second a RoMa v2
answer more than 10 m away replaces the position.
"""

import json
import sys
import time

import cv2
import numpy as np
import torch
from ground import SIDE, corners_on_ground, cut
from net import STRIDES, Net
from solver import Sensors, View, hypotheses, refine, sample
from train import POINTS, WEIGHTS

from visnav import camera, navigator, scenario
from visnav.area import ASTANA, ROOT

CAM_TO_BODY = np.array([[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]])
CROP = (camera.W - camera.H) // 2
F = camera.FOCAL * SIDE / camera.H
K = np.array([F, F, SIDE / 2 - 0.5, SIDE / 2 - 0.5])
START_M, KEEP = 3.5, 128


class Pilot:
    def __init__(self, weights: str, sensors: bool, many: bool):
        m = np.load(ASTANA.dir / "map.npz")
        self.map, self.mask, self.west, self.north = m["bgr"], m["mask"], float(m["west"]), float(m["north"])
        self.gsd = 0.25
        self.net = Net(pretrained=False).cuda().eval()
        self.net.load_state_dict(torch.load(WEIGHTS / f"{weights}.pt", weights_only=True))
        self.sensors, self.many, self.rng = sensors, many, np.random.default_rng(0)

    def pixels(self, q):
        return np.column_stack([(q[:, 0] - self.west) / self.gsd - 0.5, (self.north - q[:, 1]) / self.gsd - 0.5])

    @torch.no_grad()
    def locate(self, img, R, C, height):
        """R (world to camera) and C are the starting guess, height the measured one. Returns the refined R, C."""
        flat = lambda q: np.zeros(len(q))
        # Only the map near the drone is warped.
        c0, r0 = (self.pixels(C[None, :2])[0] - 1000).astype(int).clip(0)
        near = lambda q: self.pixels(q) - [c0, r0]
        part = [i[r0 : r0 + 2000, c0 : c0 + 2000] for i in (self.map, self.mask)]
        (ref, ok), metres = cut(part, near, corners_on_ground(R, C, K, flat))
        v, u = np.nonzero(ok > 250 if ok.max() > 1 else ok > 0)
        if len(u) < 5000:
            return None
        pick = self.rng.choice(len(u), POINTS, replace=False)
        px = np.column_stack([u, v])[pick].astype(np.float32)
        o = np.array([*C[:2], 0])
        X = np.column_stack([metres(px), np.zeros(POINTS)]) - o
        g = lambda x: torch.from_numpy(np.ascontiguousarray(x, np.float32)).cuda()[None]
        pics = torch.stack([torch.from_numpy(i[:, :, ::-1].copy()) for i in (img, ref)]).cuda().permute(0, 3, 1, 2)
        with torch.autocast("cuda", torch.bfloat16):
            out = self.net(pics.float() / 255)
        Rm, tm = g(R), g(-R @ (C - o))
        Rm, tm = hypotheses(Rm, tm) if self.many else (Rm[:, None], tm[:, None])
        s = None
        if self.sensors:
            zero = lambda q: (torch.zeros_like(q[..., 0]),) * 3
            s = Sensors(g(-R[:, 2]), g(np.array(height / -R[2, 2])), zero, gravity_std=0.015, distance_std=2.0)
        for k, ((f, w), stride) in enumerate(zip(out, STRIDES, strict=True)):
            view = View(f[:1], w[:1], g(X), sample(f[1:], g(px)[None], stride)[:, 0],
                        sample(w[1:], g(px)[None], stride)[:, 0, :, 0], torch.ones(1, POINTS, dtype=torch.bool, device="cuda"),
                        g(K), (SIDE, SIDE), stride)  # fmt: skip
            Rm, tm, cost = refine(Rm, tm, view, s)
            if k == 0 and self.many:
                best = cost[0].topk(KEEP, largest=False).indices
                Rm, tm = Rm[:, best], tm[:, best]
        i = cost[0].argmin()
        R1, t1 = Rm[0, i].double().cpu().numpy(), tm[0, i].double().cpu().numpy()
        return R1, -R1.T @ t1 + o


def passes(seed):
    """Stretches of flight above one mapped photo, after GPS was lost, at cruising height."""
    run = ROOT / f"runs/rec_{seed:03d}"
    meta, sc = json.loads((run / "flight.json").read_text()), scenario.make(seed)
    pose, tel = np.loadtxt(run / "poses.csv", delimiter=",", skiprows=1), np.load(run / "telemetry.npz")
    cut_at = next(e["t"] for e in meta["events"] if e["kind"] == "reached" and e["value"] >= sc.cut_after)
    patches, mount, out, last = np.load(ASTANA.dir / "map.npz")["patches"], camera.euler(sc.mount_deg), [], None
    for f in sorted((run / "frames").glob("*.jpg")):
        t = int(f.stem) / 1000
        at = np.array([np.interp(t, pose[:, 0], pose[:, j]) for j in (1, 2, 3)])
        over = [i for i, (x0, y0, x1, y1) in enumerate(patches) if x0 < at[0] < x1 and y0 < at[1] < y1]
        if t < cut_at or at[2] < 100 or not over:
            last = None
            continue
        if over[0] != last:
            out.append([])
            last = over[0]
        true = (camera.rotation(camera.quaternion_at(t, pose[:, [0, 4, 5, 6, 7]])) @ CAM_TO_BODY).T
        felt = (camera.px4_rotation(camera.quaternion_at(t, tel["attitude"])) @ mount.T @ CAM_TO_BODY).T
        h = float(np.interp(t, tel["height"][:, 0], tel["height"][:, 1])) * sc.height_scale
        out[-1].append((f, t, over[0], true, at, felt, h))
    return run, sc, [p for p in out if len(p) >= 5]


def angle(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1))))


def main() -> None:
    flags = [a for a in sys.argv[2:] if a.startswith("--")]
    free = "--free" in flags or "--rescue" in flags
    cv2.setNumThreads(4)
    p = Pilot(sys.argv[1], "--no-sensors" not in flags, "--one" not in flags)
    nav, rows, resets, times = navigator.Navigator(np.zeros((1, 4)), (0, 0), 1.0), [], 0, []
    rng = np.random.default_rng(0)
    for seed in scenario.DEV_SEEDS:
        run, sc, stretches = passes(seed)
        for stretch in stretches:
            last_look = -9.0
            C, turn = stretch[0][4] + [*rng.normal(0, START_M, 2), 0], np.eye(3)
            for f, t, patch, Rt, Ct, felt, h in stretch:
                img = sc.degrade(cv2.imread(str(f)), t)[:, CROP : CROP + camera.H]
                img = cv2.resize(img, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
                torch.cuda.synchronize()
                start = time.perf_counter()
                # Tilt is measured afresh in every frame; the heading error found so far is kept.
                guess = felt @ turn, np.array([*C[:2], h])
                r = guess if "--blind" in flags else p.locate(img, *guess, h)
                times.append(time.perf_counter() - start)
                if r is None:
                    continue
                R1, C1 = r
                move, off = float(np.linalg.norm(C1 - Ct)), angle(R1, Rt)
                roma, fix, d = None, None, run / f"matches/{f.stem}_{patch}.npz"
                if d.exists():
                    d = np.load(d)
                    cv2.setRNGSeed(0)
                    fix = nav._solve(d["a"], d["b"], d["c"])
                    roma = -1.0 if fix is None else float(np.hypot(*(fix[0] - Ct[:2])))
                rows.append((seed, t, move, off, float(np.hypot(*(C1 - Ct)[:2])), roma, patch, *map(float, C1 - Ct)))
                if free:
                    if "--rescue" in flags and roma is not None and t - last_look >= 1:
                        last_look = t
                        if fix is not None and np.hypot(*(fix[0] - C1[:2])) > 10:
                            resets, C, turn = resets + 1, np.array([*fix[0], h]), np.eye(3)
                            continue
                elif move > 20 or off > 20:
                    resets, C, turn = resets + 1, Ct, np.eye(3)
                    continue
                C, world = C1, felt.T @ R1  # rotation about the vertical that takes the felt attitude to the found one
                yaw = np.arctan2(world[1, 0] - world[0, 1], world[0, 0] + world[1, 1])
                turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    e = np.array([r[2:5] for r in rows])
    both = [(r[4], r[5]) for r in rows if r[5] is not None]
    known = np.array([b for b in both if b[1] >= 0])
    out = {"version": " ".join(sys.argv[1:]), "frames": len(rows), "median_m": round(float(np.median(e[:, 0])), 2),
           "median_deg": round(float(np.median(e[:, 1])), 2),
           "within_1_3_5_10": [round(100 * float(np.mean((e[:, 0] < k) & (e[:, 1] < k))), 1) for k in (1, 3, 5, 10)],
           "beyond_20_m": round(100 * float(np.mean(e[:, 0] > 20)), 1),
           "worst_m": round(float(e[:, 0].max()), 1), "resets": resets, "ms": round(1000 * float(np.median(times)), 1),
           "same_frames_as_roma": len(known), "horizontal_median_here": round(float(np.median(known[:, 0])), 2),
           "horizontal_median_roma": round(float(np.median(known[:, 1])), 2), "roma_gave_no_answer": len(both) - len(known)}  # fmt: skip
    (ROOT / "runs/pilot").mkdir(exist_ok=True)
    (ROOT / f"runs/pilot/{'_'.join(sys.argv[1:])}.json").write_text(json.dumps({**out, "rows": rows}))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
