#!/usr/bin/env python3
"""R-TOD Fig. 1-style chart: mean cycle time vs mean end-to-end latency, one pair of bars per setting.

Fig. 1 of the paper only introduces the problem (before any fix), so by default this plots the two
"problem" settings: serial and parallel fetch, both with Picamera2's default queue=True.
The newest CSV of each variant in logs/ is used; warm-up frames are skipped.
The PNG goes to the repo-level figures/ folder.

    python3 plot_fig1.py                                   # default + default_par
    python3 plot_fig1.py --variants default noqueue ...    # other variants (later, for the solution part)
"""
import argparse
import csv
import glob
import os
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

LABELS = {
    "default": "Serial\n(queue=True)",
    "default_par": "Parallel fetch\n(queue=True)",
    "noqueue": "Serial\n(queue=False)",
    "noqueue_par": "Parallel fetch\n(queue=False)",
    "ondemand": "Serial\n(on-demand)",
    "ondemand_par": "Parallel fetch\n(on-demand)",
}
CYCLE_C, E2E_C = "#257de0", "#f47230"          # categorical slots 1 and 2 (dataviz reference palette)
TEXT, TEXT2, GRID = "#1a1a1a", "#6b6b6b", "#e4e4e4"


def newest(tag):
    found = sorted(glob.glob(os.path.join(HERE, "logs", f"rtod_{tag}_run*.csv")), key=os.path.getmtime)
    if not found:
        raise SystemExit(f"no CSV for variant '{tag}' in logs/")
    return found[-1]


def load(path, skip):
    rows = list(csv.DictReader(open(path)))[skip:]
    cyc = [float(r["cycle_time_ms"]) for r in rows if r["cycle_time_ms"]]
    e2e = [float(r["e2e_latency_ms"]) for r in rows]
    return np.mean(cyc), np.mean(e2e), len(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", default=["default", "default_par"])
    p.add_argument("--skip", type=int, default=5, help="warm-up frames to skip (default 5)")
    p.add_argument("--out", default=os.path.join(REPO, "figures", "rtod_jang_rtss2020",
                                                 f"fig1_cycle_vs_e2e_{date.today()}.png"))
    p.add_argument("--note", default="Raspberry Pi 5 (CPU), YOLO11n NCNN FP16, 4 threads; OV5647 640x480 @ 30 fps; "
                                     "display on; hand test, dim room (exposure 33 ms)")
    a = p.parse_args()

    files = {t: newest(t) for t in a.variants}
    data = {t: load(f, a.skip) for t, f in files.items()}
    tags = a.variants
    cyc = np.array([data[t][0] for t in tags])
    e2e = np.array([data[t][1] for t in tags])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT})
    fig, ax = plt.subplots(figsize=(6.4, 1.2 + 0.85 * len(tags)), dpi=200)
    y = np.arange(len(tags))[::-1]
    h = 0.34
    b1 = ax.barh(y + h / 2 + 0.01, cyc, h, color=CYCLE_C, label="Cycle time")
    b2 = ax.barh(y - h / 2 - 0.01, e2e, h, color=E2E_C, label="End-to-end latency")
    for bars, vals in ((b1, cyc), (b2, e2e)):
        for bar, v in zip(bars, vals):
            ax.text(v + 2, bar.get_y() + bar.get_height() / 2, f"{v:.0f}", va="center", fontsize=8.5)
    ax.set_yticks(y, [LABELS.get(t, t) for t in tags])
    ax.set_xlabel("Time (ms), mean over frames")
    ax.set_xlim(0, max(e2e.max(), cyc.max()) * 1.12)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8,
              handlelength=1.2, borderaxespad=0.2)
    ax.set_title("Average end-to-end latency and cycle time, YOLO11n on Raspberry Pi 5",
                 loc="left", fontsize=10.5, pad=24)
    ns = ", ".join(f"{data[t][2]}" for t in tags)
    fig.text(0.01, 0.01, f"{a.note}.\nFrames per setting after {a.skip} warm-up: {ns}. Cycle time = t6 − previous "
             "t6; e2e = t6 − t1 (t1 = SensorTimestamp, start of readout;\nexcludes exposure and the paper's "
             "d_capt). Paper reference, Jetson AGX Xavier + YOLOv3: cycle 163 ms, e2e 1070 ms.",
             fontsize=6.5, color=TEXT2, va="bottom")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, facecolor="white")
    print("Saved", a.out)
    for t in tags:
        print(f"  {t:14s} cycle {data[t][0]:6.1f}  e2e {data[t][1]:6.1f}  n={data[t][2]}  {os.path.basename(files[t])}")


if __name__ == "__main__":
    main()
