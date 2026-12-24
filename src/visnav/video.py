"""Demo video of one flight: what the camera saw, and where the drone was and thought it was.

python -m visnav.video live_map_101 docs/demo.mp4
"""

import argparse
import json
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from visnav.area import ASTANA, ROOT, Area
from visnav.scenario import make

W, H, FPS = 1280, 720, 25
TRUE, BELIEVED, INK, MUTED = (255, 255, 255), (60, 170, 255), (240, 240, 240), (170, 170, 170)  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(img, s, xy, size=0.6, color=INK, thick=1):
    cv2.putText(img, s, xy, FONT, size, color, thick, cv2.LINE_AA)


def render(area: Area, name: str, out, speed: float = 10.0) -> None:
    run = ROOT / "runs" / name
    meta = json.loads((run / "flight.json").read_text())
    sc = make(meta["scenario"]["seed"])
    true = np.loadtxt(run / "poses.csv", delimiter=",", skiprows=1)[:, :4]
    track = np.array(meta["track"])
    track = track[np.unique(track[:, 3], return_index=True)[1]]
    est = np.column_stack([track[:, 3], *area.to_local(track[:, 0], track[:, 1])])
    cut = next(e["t"] for e in meta["events"] if e["kind"] == "gps_cut")
    fixes = np.empty(0)
    if (run / "navigator.npz").exists():
        m = np.load(run / "navigator.npz")["matches"]
        fixes = m[m[:, 2] > 0, 0] if len(m) else fixes
    # Map: only what the drone carries, on dark ground.
    onboard = np.load(area.dir / "map.npz")
    pts = np.vstack([true[:, 1:3], [[0, 0]]])
    lo, hi = pts.min(0) - 250, pts.max(0) + 250
    side = max(hi - lo)
    mid = (lo + hi) / 2
    x0, y1 = mid[0] - side / 2, mid[1] + side / 2
    s = H / side
    M = np.float32([[0.25 * s, 0, (onboard["west"] - x0) * s], [0, 0.25 * s, (y1 - onboard["north"]) * s]])
    seen = np.where(onboard["mask"][..., None] > 0, onboard["bgr"], 38).astype(np.uint8)
    base = cv2.warpAffine(cv2.GaussianBlur(seen, (0, 0), 0.5 / (0.25 * s) / 2), M, (H, H), borderValue=(38, 38, 38))
    
    def px(p):
        return int((p[0] - x0) * s), int((y1 - p[1]) * s)

    centers = {p.site: p.center for p in area.patches(area.map_date)}
    text(base, "home", (px((0, 0))[0] + 8, px((0, 0))[1] + 4), 0.45)
    cv2.circle(base, px((0, 0)), 4, INK, -1, cv2.LINE_AA)

    ff = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "26", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)  # fmt: skip
    files = sorted((run / "frames").glob("*.jpg"))
    times = np.array([int(f.stem) / 1000 for f in files])
    start, end = max(cut - 40, true[0, 0]), true[true[:, 3] > 1, 0].max() + 3
    drawn, last_t = base.copy(), start
    for t in np.arange(start, end, speed / FPS):
        at = np.array([np.interp(t, true[:, 0], true[:, k]) for k in (1, 2, 3)])
        be = np.array([np.interp(t, est[:, 0], est[:, k]) for k in (1, 2)])
        for rows, color in ((true, TRUE), (est, BELIEVED)):
            k = (rows[:, 0] >= last_t) & (rows[:, 0] <= t)
            line = np.array([px(p) for p in rows[k][:, 1:3]], np.int32).reshape(-1, 1, 2)
            if len(line) > 1:
                cv2.polylines(drawn, [line], False, color, 2, cv2.LINE_AA)
        last_t = t
        right = drawn.copy()
        for i, site in enumerate(sc.route, 1):
            c = px(centers[site])
            cv2.circle(right, c, 11, (30, 30, 30), -1, cv2.LINE_AA)
            cv2.circle(right, c, 11, INK, 1, cv2.LINE_AA)
            cv2.putText(right, str(i), (c[0] - 5, c[1] + 5), FONT, 0.45, INK, 1, cv2.LINE_AA)
        cv2.circle(right, px(be), 7, BELIEVED, 2, cv2.LINE_AA)
        cv2.circle(right, px(at), 5, TRUE, -1, cv2.LINE_AA)
        frame = np.full((H, W, 3), 24, np.uint8)
        frame[:, W - H :] = right
        cam = cv2.imread(str(files[np.clip(np.searchsorted(times, t), 0, len(files) - 1)]))
        cam = cv2.resize(sc.degrade(cam, t), (W - H, (W - H) * 3 // 4), interpolation=cv2.INTER_AREA)
        frame[60 : 60 + cam.shape[0], : W - H] = cam
        text(frame, "Onboard camera", (16, 38), 0.65)
        lost = t >= cut
        y = 60 + cam.shape[0] + 40
        text(frame, "GPS LOST" if lost else "GPS working", (16, y), 0.9, (80, 90, 255) if lost else (140, 220, 140), 2)
        if lost:
            text(frame, f"{t - cut:.0f} s on camera only", (190, y), 0.6)
        text(frame, f"Position error {np.hypot(*(be - at[:2])):.0f} m", (16, y + 40), 0.7)
        text(frame, f"Height {at[2]:.0f} m", (300, y + 40), 0.6, MUTED)
        if lost and len(fixes) and 0 <= t - fixes[np.searchsorted(fixes, t) - 1] < 2:
            text(frame, "Matched to map photo", (16, y + 78), 0.6, (140, 220, 140))
        elif lost:
            text(frame, "Measuring motion from camera", (16, y + 78), 0.6, MUTED)
        text(frame, "true path", (W - H + 40, 30), 0.5)
        cv2.line(frame, (W - H + 12, 25), (W - H + 34, 25), TRUE, 2)
        text(frame, "drone's own estimate", (W - H + 40, 52), 0.5)
        cv2.line(frame, (W - H + 12, 47), (W - H + 34, 47), BELIEVED, 2)
        text(frame, f"{speed:.0f}x speed. Simulated flight; photos: fMoW, DigitalGlobe", (W - H + 12, H - 14), 0.42, MUTED)
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--speed", type=float, default=10.0, help="times real time")
    a = p.parse_args()
    render(ASTANA, a.run, a.out, a.speed)
