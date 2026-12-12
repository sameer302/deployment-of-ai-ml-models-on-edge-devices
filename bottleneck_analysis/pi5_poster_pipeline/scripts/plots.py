#!/usr/bin/env python3
"""data/summary.csv -> poster figures in figures/ (PDF vector + PNG 300 dpi).

Style (PROTOCOL.md §4 Phase 4, text size reduced to 10-12 pt at 24 cm width on user request): wide and short, white background, no titles,
units on every axis, one strong colour for "ours / highlighted" and grey for everything else,
error bars = sd across repeats.
Fig 3-D shows mean latency only: p99 stays within 10 ms of the mean at every thread count (summary.csv).

  python3 plots.py           # all figures
  python3 plots.py fig1      # the gap: vendor / NPU alone / live baseline / live optimized, camera ceiling
  python3 plots.py fig2      # per-stage time per frame: baseline (B0_heavy) and optimized (FINAL_heavy)
  python3 plots.py fig3      # Level A staircase B0 -> +O2 -> +O1 (Phase 3 batch): FPS and latency mean/p99
  python3 plots.py fig3d     # fallback Level D: CPU-only thread sweep (Phase 1C)
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
FIGS = os.path.join(HERE, "..", "figures")
CM = 1 / 2.54
STRONG = "#257de0"   # highlighted series
GREY = "#8c8c8c"     # everything else
INK, INK2 = "#191919", "#666666"
FONT, VAL, SMALL = 12, 11, 10   # base, value labels, notes (user request 2026-12-12: smaller text)
W = 24 * CM                      # figure width; scale up on the poster
plt.rcParams.update({"font.size": FONT, "axes.labelsize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
                     "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1, "pdf.fonttype": 42})


def summary(phase=None):
    """variant -> summary row. With phase given, only that phase. Otherwise a variant that appears in several
    phases (B0_light: phase2, phase3, final) is taken from the final confirmation run if it exists (the
    numbers the poster quotes, PROTOCOL.md), else from the earliest of phase1/phase2/phase3."""
    order = ["final", "phase1", "phase2", "phase3", "pcie_gen2"]
    rows = []
    with open(os.path.join(DATA, "summary.csv")) as f:
        rows = [r for r in csv.DictReader(f) if phase is None or r["phase"] == phase]
    rows.sort(key=lambda r: order.index(r["phase"]) if r["phase"] in order else len(order))
    out = {}
    for r in rows:
        out.setdefault(r["variant"], r)
    return out


def val(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", "nan") else float("nan")


def save(fig, name):
    os.makedirs(FIGS, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), dpi=300, facecolor="white", bbox_inches="tight")
    print(f"[plots] figures/{name}.pdf/.png")


def fig3d():
    s = summary()
    threads = [1, 2, 3, 4, 6, 8]
    fig, (ax_f, ax_l) = plt.subplots(1, 2, figsize=(W, 6.5 * CM), sharex=True)
    for b, label, color in (("torch", "PyTorch", GREY), ("ncnn", "NCNN", STRONG)):
        rows = [s[f"1C_{b}_t{t}"] for t in threads]
        fps = [val(r, "fps_mean") for r in rows]
        fps_sd = [val(r, "fps_sd") for r in rows]
        lat = [val(r, "latency_mean_ms_mean") for r in rows]
        lat_sd = [val(r, "latency_mean_ms_sd") for r in rows]
        kw = dict(color=color, lw=2, marker="o", ms=8, capsize=3, elinewidth=1.5)
        ax_f.errorbar(threads, fps, yerr=fps_sd, **kw)
        ax_l.errorbar(threads, lat, yerr=lat_sd, **kw)
        best = max(range(len(threads)), key=lambda i: fps[i])
        ax_f.annotate(f"{fps[best]:.1f}", (threads[best], fps[best]), textcoords="offset points",
                      xytext=(0, 12), ha="center", va="bottom", color=INK, fontsize=VAL,
                      bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ax_f.annotate(label, (threads[-1], fps[-1]), textcoords="offset points", xytext=(10, 0),
                      va="center", color=INK, fontsize=SMALL)
        ax_l.annotate(label, (threads[-1], lat[-1]), textcoords="offset points", xytext=(10, 0),
                      va="center", color=INK, fontsize=SMALL)
    ax_f.set_ylabel("Throughput (FPS)")
    ax_l.set_ylabel("Latency (ms)")
    ax_f.set_ylim(0, 16)
    ax_l.set_ylim(0, 480)
    for ax in (ax_f, ax_l):
        ax.set_xlabel("CPU threads")
        ax.set_xticks(threads)
        ax.axvline(4, color=INK2, lw=1, ls=":", zorder=0)            # 4 physical cores
        ax.grid(axis="y", color="#e6e6e6", lw=1)
        ax.set_axisbelow(True)
        ax.set_xlim(0.5, 9.8)
    fig.tight_layout(w_pad=3)
    save(fig, "fig3D_cpu_thread_sweep")


MODE = "1296x972"    # camera mode chosen at Gate 1
VENDOR_FPS = 157.0   # Hailo Model Zoo, HAILO8L yolov11n, batch 1 (LOG.md, Phase 1A); not in our data files


def fig1():
    """The gap: vendor vs NPU-only vs live pipeline FPS; camera ceiling as a dashed line."""
    s = summary()
    bars = [("Vendor benchmark (PC host, PCIe Gen3 x4)", VENDOR_FPS, 0, GREY),
            ("NPU alone on Pi 5 (PCIe Gen3 x1)", val(s["1B_npu_only"], "fps_mean"), val(s["1B_npu_only"], "fps_sd"), GREY),
            ("Live pipeline, baseline", val(s["B0_light"], "fps_mean"), val(s["B0_light"], "fps_sd"), GREY)]
    opt = s.get("FINAL_light") or s.get("O2O1_light")
    if opt:
        bars.append(("Live pipeline, optimized", val(opt, "fps_mean"), val(opt, "fps_sd"), STRONG))
        print(f"[plots] fig1 optimized bar from {opt['phase']}/{opt['variant']}, baseline from "
              f"{s['B0_light']['phase']}")
    ceiling = val(s[f"1D_ceiling_{MODE}"], "fps_mean")
    fig, ax = plt.subplots(figsize=(W, 7 * CM))
    y = list(range(len(bars)))[::-1]
    for yi, (lab, v, sd, c) in zip(y, bars):
        ax.barh(yi, v, height=0.6, color=c, xerr=sd if sd else None, ecolor=INK2, capsize=2)
        ax.text(v + max(sd, 0) + 2, yi, f"{v:.0f} FPS", va="center", ha="left", color=INK, fontsize=VAL,
                fontweight="bold" if c == STRONG else "normal", zorder=3,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.set_yticks(y)
    ax.set_yticklabels([b[0] for b in bars], color=INK)
    ax.axvline(ceiling, color=INK, lw=1.2, ls="--", zorder=0)
    ax.text(ceiling + 1.5, len(bars) - 0.4, f"camera ceiling {ceiling:.0f} FPS (1296x972 mode)", color=INK,
            fontsize=SMALL, ha="left", va="bottom")
    ax.set_xlabel("Throughput (FPS)")
    ax.set_xlim(0, VENDOR_FPS * 1.15)
    ax.set_ylim(-0.5, len(bars) - 0.1)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig1_gap")


STAGES = [("capture_floor", "Sensor readout + ISP + copy"), ("buffer_wait", "Frame waiting"),
          ("pre", "Pre-processing"), ("queue_to_npu", "Queue to NPU"), ("npu", "NPU inference"),
          ("post", "Post-processing"), ("draw_sink", "Draw + display")]
SHORT = {"capture_floor": "readout", "buffer_wait": "waiting", "pre": "pre-proc.", "queue_to_npu": "queue",
         "npu": "NPU", "post": "post-proc.", "draw_sink": "draw"}
# Okabe-Ito based, colour-blind safe; camera stages grey, NPU in the study's strong blue
STAGE_COL = {"capture_floor": "#7f7f7f", "buffer_wait": "#d0d0d0", "pre": "#E69F00", "queue_to_npu": "#F0E442",
             "npu": STRONG, "post": "#009E73", "draw_sink": "#CC79A7"}


def stage_means(variant):
    """Mean ms per stage over repeats. capture_wait is split into its floor and the rest. The floor is the
    mean capture latency (t_got_frame - SensorTimestamp) of the capture-only loop in Phase 1D for the same
    mode (sensor readout + ISP + copy, nothing else running); the rest is time the ready frame waited.
    (A first version used each run's 1st percentile, which overestimated the floor: 30.5 vs 23.3 ms.)"""
    import glob
    import numpy as np
    files = sorted(glob.glob(os.path.join(DATA, "raw", "*", variant, "run_*.csv")))
    fl = []
    for f in sorted(glob.glob(os.path.join(DATA, "raw", "phase1", f"1D_ceiling_{MODE}", "run_*.csv"))):
        c = np.genfromtxt(f, delimiter=",", names=True)
        fl.append(((c["t_got_frame_ns"] - c["sensor_ts_ns"]) / 1e6).mean())
    floor = float(np.mean(fl))
    per = []
    for f in files:
        d = np.genfromtxt(f, delimiter=",", names=True)
        cw = (d["t_got_frame_ns"] - d["sensor_ts_ns"]) / 1e6
        per.append({"capture_floor": floor, "buffer_wait": cw.mean() - floor,
                    "pre": ((d["t_pre_done_ns"] - d["t_got_frame_ns"]) / 1e6).mean(),
                    "queue_to_npu": ((d["t_infer_submit_ns"] - d["t_pre_done_ns"]) / 1e6).mean(),
                    "npu": ((d["t_infer_done_ns"] - d["t_infer_submit_ns"]) / 1e6).mean(),
                    "post": ((d["t_post_done_ns"] - d["t_infer_done_ns"]) / 1e6).mean(),
                    "draw_sink": ((d["t_sink_done_ns"] - d["t_post_done_ns"]) / 1e6).mean()})
    return {k: float(np.mean([p[k] for p in per])) for k in per[0]}, len(per)


def fig2():
    """Where the time goes: stacked bar of mean ms per stage (B0, and FINAL if present)."""
    variants = [("B0_heavy", "Baseline")]
    if glob_exists("FINAL_heavy"):
        variants.append(("FINAL_heavy", "Optimized"))
    rows, table = [], []
    for v, lab in variants:
        m, n = stage_means(v)
        rows.append((lab, m))
        table.append({"variant": v, "repeats": n, **{k: round(x, 3) for k, x in m.items()},
                      "total_ms": round(sum(m.values()), 3)})
    with open(os.path.join(FIGS, "fig2_stage_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    fig, ax = plt.subplots(figsize=(W, 6 * CM if len(rows) == 1 else 8.5 * CM))
    ys = [i * 1.25 for i in range(len(rows))][::-1]
    for yi, (lab, m) in zip(ys, rows):
        left = 0.0
        for k, name in STAGES:
            wdt = m[k]
            ax.barh(yi, wdt, left=left, height=0.55, color=STAGE_COL[k], edgecolor="white", linewidth=1,
                    hatch="///" if k == "buffer_wait" else None)
            if wdt >= 3:
                ax.text(left + wdt / 2, yi, f"{wdt:.1f}", ha="center", va="center", fontsize=VAL,
                        color="white" if k in ("npu", "capture_floor") else INK)
            left += wdt
        ax.text(left + 1, yi, f"{left:.1f} ms", va="center", ha="left", color=INK, fontsize=VAL,
                fontweight="bold")
        small = "  |  ".join(f"{SHORT[k]} {m[k]:.1f}" for k, _ in STAGES if m[k] < 3)
        ax.text(0, yi - 0.36, f"small stages (ms): {small}", va="top", ha="left", color=INK2, fontsize=SMALL)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], color=INK)
    ax.set_xlabel("Time per frame, sensor timestamp to display (ms)")
    ax.set_xlim(0, max(sum(m.values()) for _, m in rows) * 1.13)
    ax.set_ylim(min(ys) - 0.75, max(ys) + 0.45)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(facecolor=STAGE_COL[k], edgecolor="white", hatch="///" if k == "buffer_wait" else None,
                              label=name) for k, name in STAGES]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
              fontsize=SMALL, handlelength=1.4, columnspacing=1.4)
    fig.tight_layout()
    save(fig, "fig2_stages")


FIG3_STEPS = [("B0_light", "Baseline"), ("O2_light", "+ threads\n(O2)"),
              ("O2O1_light", "+ ISP resize\n(O1)")]


def fig3():
    """Fallback Level A staircase (Gate 3): kept changes only, all steps from the Phase 3 batch (one session,
    lights on). O4 and O3 were tested and reverted (no significant effect); that goes in the caption."""
    s = summary("phase3")
    ceiling = val(summary()[f"1D_ceiling_{MODE}"], "fps_mean")
    labs = [lab for _, lab in FIG3_STEPS]
    rows = [s[v] for v, _ in FIG3_STEPS]
    x = list(range(len(rows)))
    fig, (ax_f, ax_l) = plt.subplots(1, 2, figsize=(W, 7.5 * CM), gridspec_kw={"width_ratios": [1, 1.35]})
    # left: throughput, final step highlighted
    fps = [val(r, "fps_mean") for r in rows]
    cols = [GREY] * (len(rows) - 1) + [STRONG]
    ax_f.bar(x, fps, width=0.6, color=cols, yerr=[val(r, "fps_sd") for r in rows], ecolor=INK2, capsize=2)
    for xi, v in zip(x, fps):
        ax_f.text(xi, v - 1.5, f"{v:.1f}", ha="center", va="top", color="white", fontsize=VAL)
    ax_f.axhline(ceiling, color=INK, lw=1.2, ls="--")
    ax_f.text(len(rows) - 0.5, ceiling + 1, f"camera ceiling {ceiling:.0f} FPS", color=INK, fontsize=SMALL,
              ha="right", va="bottom")
    ax_f.set_ylabel("Throughput (FPS)")
    ax_f.set_ylim(0, 60)
    # right: latency, mean and p99 side by side per step
    lat = [val(r, "latency_mean_ms_mean") for r in rows]
    lat_sd = [val(r, "latency_mean_ms_sd") for r in rows]
    p99 = [val(r, "latency_p99_ms_mean") for r in rows]
    p99_sd = [val(r, "latency_p99_ms_sd") for r in rows]
    w = 0.36
    ax_l.bar([xi - w / 2 for xi in x], lat, width=w, color=STRONG, yerr=lat_sd, ecolor=INK2, capsize=2,
             label="mean")
    ax_l.bar([xi + w / 2 for xi in x], p99, width=w, color="#a6c8f0", yerr=p99_sd, ecolor=INK2, capsize=2,
             label="p99")
    for xi, v, p in zip(x, lat, p99):
        ax_l.text(xi - w / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", color=INK, fontsize=VAL)
        ax_l.text(xi + w / 2, p + 1.2, f"{p:.1f}", ha="center", va="bottom", color=INK, fontsize=VAL)
    ax_l.set_ylabel("Latency (ms)")
    ax_l.set_ylim(0, 88)
    ax_l.legend(loc="upper right", frameon=False, fontsize=SMALL, ncol=2, handlelength=1.2)
    for ax in (ax_f, ax_l):
        ax.set_xticks(x)
        ax.set_xticklabels(labs, color=INK)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.55, len(rows) - 0.45)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig3_staircase")


def glob_exists(variant):
    import glob
    return bool(glob.glob(os.path.join(DATA, "raw", "*", variant, "run_*.csv")))


if __name__ == "__main__":
    figs = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig3d": fig3d}
    for name in (sys.argv[1:] or ["all"]):
        for f in (figs.values() if name == "all" else [figs[name]]):
            f()
