"""Figures for the report, drawn from recorded results only.

python -m visnav.figures tuning|held_out|planner|flight docs/figure.png
"""

import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visnav.area import ASTANA, ROOT
from visnav.evaluate import LIMIT_M

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLOR = {"map": "#257de0", "odometry": "#f47230", "none": "#00b894"}
NAME = {"map": "Camera + map", "odometry": "Camera only, no map", "none": "Plain PX4"}
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titlesize": 12, "figure.dpi": 150, "savefig.bbox": "tight",
})  # fmt: skip


def tuning(out: str) -> None:
    rows = list(csv.DictReader((ROOT / "experiments/autoresearch/results.tsv").open(), delimiter="\t"))
    score = np.array([float(r["score"]) for r in rows])
    kept = np.array([r["status"] == "keep" for r in rows])
    best = np.minimum.accumulate(np.where(kept, score, np.inf))
    n = np.arange(1, len(rows) + 1)
    _, ax = plt.subplots(figsize=(8, 3.6))
    ax.step(n, best, where="post", color=COLOR["map"], lw=2)
    ax.scatter(n[~kept], score[~kept], s=40, facecolor="white", edgecolor=MUTED, label="tried, dropped", zorder=3)
    ax.scatter(n[kept], score[kept], s=44, color=COLOR["map"], edgecolor="white", lw=1.5, label="kept", zorder=4)
    ax.annotate(f"{best[0]:.0f} m", (n[0], best[0]), xytext=(8, 0), textcoords="offset points", va="center")
    ax.annotate(f"{best[-1]:.0f} m", (n[-1], best[-1]), xytext=(8, 0), textcoords="offset points", va="center")
    ax.set(ylim=(0, None), xticks=n, xlabel="experiment", ylabel="metres",
           title="Position error on six development flights (95th percentile)")  # fmt: skip
    ax.yaxis.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    plt.savefig(out)


def held_out(out: str) -> None:
    """Every flight as a dot: how far from home it landed."""
    rows = json.loads((ROOT / "experiments/04_held_out/results.json").read_text())
    _, ax = plt.subplots(figsize=(8, 3.2))
    for y, nav in enumerate(("none", "odometry", "map")):
        mine = sorted((r for r in rows if r["navigator"] == nav), key=lambda r: r["run"])
        x = np.maximum([r["landed_from_home_m"] for r in mine], 0.5)
        ok = np.array([r["success"] for r in mine])
        dy = y + np.linspace(-0.22, 0.22, len(mine))
        ax.scatter(x[ok], dy[ok], s=46, color=COLOR[nav], edgecolor="white", lw=1)
        ax.scatter(x[~ok], dy[~ok], s=40, marker="x", color=COLOR[nav], lw=2)
        ax.annotate(f"{ok.sum()} of {len(mine)} succeeded", (1.02, y), xycoords=("axes fraction", "data"), va="center")
    ax.axvline(LIMIT_M, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"limit {LIMIT_M:.0f} m", (LIMIT_M, 2.45), xytext=(4, 0), textcoords="offset points", color=MUTED)
    ax.scatter([], [], s=46, color=MUTED, label="success")
    ax.scatter([], [], s=40, marker="x", color=MUTED, lw=2, label="failure")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.42), ncols=2)
    ax.set(xscale="log", ylim=(-0.5, 2.7), yticks=range(3), xlabel="metres from home at landing (log scale)",
           title="Twelve unseen missions, each flown three ways after losing GPS")  # fmt: skip
    ax.set_yticklabels([NAME[n] for n in ("none", "odometry", "map")], color=INK)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.xaxis.grid(color=GRID)
    ax.set_axisbelow(True)
    plt.savefig(out)


def planner(out: str) -> None:
    rows = json.loads((ROOT / "experiments/05_planner/results.json").read_text())
    _, ax = plt.subplots(figsize=(8, 3.4))
    y = np.arange(len(rows))[::-1]
    pair = {"direct": ("#f47230", "straight line"), "patches": ("#257de0", "through photo patches")}
    val = {k: np.array([r[k]["error_max_m"] for r in rows]) for k in pair}
    ax.hlines(y, val["direct"], val["patches"], color=GRID, lw=3, zorder=1)
    for k, (c, label) in pair.items():
        ax.scatter(val[k], y, s=60, color=c, edgecolor="white", lw=1.5, label=label, zorder=3)
    extra = [r["patches"]["km"] / r["direct"]["km"] - 1 for r in rows]
    for yy, e in zip(y, extra, strict=True):
        ax.annotate(f"{e:+.0%} distance", (1.02, yy), xycoords=("axes fraction", "data"), va="center", color=MUTED)
    ax.set(xlim=(0, None), yticks=y, xlabel="largest position error, metres", title="Same start and goal, two routes")
    ax.set_yticklabels([f"case {r['case']}" for r in rows], color=INK)
    ax.xaxis.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=2)
    plt.savefig(out)


def flight(out: str, runs=("live_map_101", "live_odometry_101", "live_none_101")) -> None:
    """Where one mission really went under each navigator, over the map the drone carries."""
    m = np.load(ASTANA.dir / "map.npz")
    seen = np.where(m["mask"][..., None] > 0, m["bgr"][..., ::-1], 255)[::4, ::4]
    h, w = seen.shape[:2]
    box = (float(m["west"]), float(m["west"]) + w, float(m["north"]) - h, float(m["north"]))
    _, ax = plt.subplots(figsize=(8, 6.4))
    ax.imshow(seen, extent=box, alpha=0.75, interpolation="antialiased")
    meta = json.loads((ROOT / "runs" / runs[0] / "flight.json").read_text())
    centers = {p.site: p.center for p in ASTANA.patches(ASTANA.map_date)}
    lim = [np.zeros((1, 2))]
    for run in reversed(runs):
        info = json.loads((ROOT / "runs" / run / "flight.json").read_text())
        nav = info["navigator"]
        cut = next(e["t"] for e in info["events"] if e["kind"] == "gps_cut")
        true = np.loadtxt(ROOT / "runs" / run / "poses.csv", delimiter=",", skiprows=1)
        after = true[true[:, 0] >= cut]
        ax.plot(after[:, 1], after[:, 2], color="white", lw=5)
        ax.plot(after[:, 1], after[:, 2], color=COLOR[nav], lw=2, label=NAME[nav])
        ax.plot(*after[-1, 1:3], "X", ms=11, color=COLOR[nav], mec="white", mew=1.5)
        lim.append(after[:, 1:3])
    for i, site in enumerate(meta["scenario"]["route"], 1):
        ax.annotate(str(i), centers[site], ha="center", va="center", color="white", weight="bold",
                    bbox={"boxstyle": "circle", "fc": INK, "ec": "white"})  # fmt: skip
        lim.append(np.array([centers[site]]))
    ax.annotate("home", (0, 0), xytext=(-12, 14), textcoords="offset points",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.8})  # fmt: skip
    ax.plot(0, 0, "o", ms=8, color=INK, mec="white")
    p = np.vstack(lim)
    ax.set(xlim=(p[:, 0].min() - 200, p[:, 0].max() + 200), ylim=(p[:, 1].min() - 200, p[:, 1].max() + 200),
           xlabel="metres east of home", ylabel="metres north", aspect="equal",
           title="One mission after GPS is lost at stop "
           f"{meta['scenario']['cut_after']} (X = where it landed)")  # fmt: skip
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12), ncols=3)
    ax.annotate("Photos: fMoW, DigitalGlobe", (1, 0.01), xycoords="axes fraction", ha="right", color=MUTED, size=8)
    plt.savefig(out)


if __name__ == "__main__":
    {"tuning": tuning, "held_out": held_out, "planner": planner, "flight": flight}[sys.argv[1]](sys.argv[2])
