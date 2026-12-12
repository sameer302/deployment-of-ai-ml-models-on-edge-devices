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


# ---- poster figures 1-3: print size, text >= 22 pt (user spec 2026-12-12) ------------------------------
# One colour meaning across figures: blue = optimized / ours, grey = baseline / reference.
# Fig 2 highlights "Frame waiting" (the cost the optimization removed) in orange; every other stage is grey.
# Number sources: Fig 1 and Fig 3 use the final confirmation run (summary.csv, phase "final") for baseline and
# optimized; Fig 3's middle step (O2 alone) exists only in phase3. Fig 2 uses the per-stage timing pass
# (B0_heavy from phase2, FINAL_heavy from final), so its totals (64.8 / 44.8 ms) differ from the latency in
# Fig 3 (64.5 / 45.0 ms) by up to 0.3 ms: different runs, same configuration.
BIG = 22
ORANGE = "#E69F00"


def big_rc():
    return plt.rc_context({"font.size": BIG, "axes.labelsize": BIG, "xtick.labelsize": BIG,
                           "ytick.labelsize": BIG, "legend.fontsize": BIG})


def save_print(fig, name):
    """Save at exactly the figure's print size (no bbox cropping)."""
    os.makedirs(FIGS, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), dpi=300, facecolor="white")
    w, h = fig.get_size_inches()
    print(f"[plots] figures/{name}.pdf/.png ({w:.1f} x {h:.1f} in)")


def pct(a, b):
    return (b - a) / a * 100


def fig1():
    """The gap: vendor vs NPU-only vs live pipeline FPS; camera ceiling dashed; step change between bars."""
    s = summary()
    b0, fin = s["B0_light"], s.get("FINAL_light") or s["O2O1_light"]
    print(f"[plots] fig1 baseline from {b0['phase']}, optimized from {fin['phase']}")
    bars = [("Vendor benchmark\n(PC, PCIe Gen3 x4)", VENDOR_FPS, 0, GREY),
            ("NPU alone, Pi 5\n(PCIe Gen3 x1)", val(s["1B_npu_only"], "fps_mean"), val(s["1B_npu_only"], "fps_sd"), GREY),
            ("Live pipeline,\nbaseline", val(b0, "fps_mean"), val(b0, "fps_sd"), GREY),
            ("Live pipeline,\noptimized", val(fin, "fps_mean"), val(fin, "fps_sd"), STRONG)]
    ceiling = val(s[f"1D_ceiling_{MODE}"], "fps_mean")
    with big_rc():
        fig, ax = plt.subplots(figsize=(13, 3.6))
        y = list(range(len(bars)))[::-1]
        for i, (yi, (lab, v, sd, c)) in enumerate(zip(y, bars)):
            ax.barh(yi, v, height=0.68, color=c, xerr=sd if sd else None, ecolor=INK2, capsize=2)
            txt = f"{v:.0f} FPS"
            if i:
                step = pct(bars[i - 1][1], v)
                txt += f"   {'+' if step > 0 else '−'}{abs(step):.0f}%"
            ax.text(v + max(sd, 0) + 2, yi, txt, va="center", ha="left", fontsize=BIG, zorder=3,
                    color=STRONG if c == STRONG else INK, fontweight="bold" if c == STRONG else "normal",
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ax.axvline(ceiling, color=INK, lw=1.5, ls="--", zorder=0)
        ax.text(ceiling + 2, y[0] + 0.62, f"camera ceiling {ceiling:.0f} FPS", fontsize=BIG, color=INK,
                ha="left", va="center")
        ax.set_yticks(y)
        ax.set_yticklabels([b[0] for b in bars], color=INK, linespacing=1.0)
        for t, (_, _, _, c) in zip(ax.get_yticklabels(), bars):
            t.set_color(STRONG if c == STRONG else INK)
        ax.set_xlabel("Throughput (FPS)", labelpad=2)
        ax.set_xlim(0, 185)
        ax.set_ylim(-0.45, len(bars) - 0.15)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#e6e6e6", lw=1)
        ax.set_axisbelow(True)
        fig.subplots_adjust(left=0.235, right=0.985, top=0.97, bottom=0.235)
        save_print(fig, "fig1_gap")
        plt.close(fig)


# Fig 2 segments: pre-processing + queue to NPU + post-processing merged into "Other CPU"
STAGES = [("capture_floor", "Readout + ISP"), ("buffer_wait", "Frame waiting"), ("other_cpu", "Other CPU"),
          ("npu", "NPU"), ("draw_sink", "Display")]
STAGE_COL = {"capture_floor": "#5f5f5f", "buffer_wait": ORANGE, "other_cpu": "#c4c4c4", "npu": "#8f8f8f",
             "draw_sink": "#dedede"}
STAGE_TXT = {"capture_floor": "white", "buffer_wait": INK, "other_cpu": INK, "npu": "white", "draw_sink": INK}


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
    """Where the time goes: stacked bar of mean ms per stage, baseline and optimized (per-stage timing pass)."""
    variants = [("B0_heavy", "Baseline")]
    if glob_exists("FINAL_heavy"):
        variants.append(("FINAL_heavy", "Optimized"))
    rows, table = [], []
    for v, lab in variants:
        m, n = stage_means(v)
        table.append({"variant": v, "repeats": n, **{k: round(x, 3) for k, x in m.items()},
                      "total_ms": round(sum(m.values()), 3)})
        m = dict(m, other_cpu=m["pre"] + m["queue_to_npu"] + m["post"])
        rows.append((lab, m))
    with open(os.path.join(FIGS, "fig2_stage_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    import matplotlib.patches as mpatches
    with big_rc():
        fig, ax = plt.subplots(figsize=(12, 4))
        ys = [i * 1.55 for i in range(len(rows))][::-1]
        for yi, (lab, m) in zip(ys, rows):
            left = 0.0
            above = []
            for k, _ in STAGES:
                wdt = m[k]
                ax.barh(yi, wdt, left=left, height=0.62, color=STAGE_COL[k], edgecolor="white", linewidth=1.5)
                if wdt >= 5.5:
                    ax.text(left + wdt / 2, yi, f"{wdt:.1f}", ha="center", va="center", fontsize=BIG,
                            color=STAGE_TXT[k], fontweight="bold" if k == "buffer_wait" else "normal")
                else:
                    above.append((left + wdt / 2, wdt, k))
                left += wdt
            # small segments: value above the bar, staggered so neighbours do not collide
            last_x = -99
            for cx, wdt, k in above:
                dy = 0.36 if cx - last_x > 3.5 else -0.36
                ax.text(cx, yi + dy, f"{wdt:.1f}", ha="center", va="bottom" if dy > 0 else "top", fontsize=BIG,
                        color=ORANGE if k == "buffer_wait" else INK, fontweight="bold" if k == "buffer_wait" else "normal")
                if dy > 0:
                    last_x = cx
            opt = lab == "Optimized"
            ax.text(left + 1, yi, f"{left:.1f} ms", va="center", ha="left", fontsize=BIG, fontweight="bold",
                    color=STRONG if opt else INK)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows])
        for t, (lab, _) in zip(ax.get_yticklabels(), rows):
            t.set_color(STRONG if lab == "Optimized" else INK)
        ax.set_xlabel("Time per frame, sensor to display (ms)", labelpad=2)
        ax.set_xlim(0, 75)
        ax.set_ylim(min(ys) - 0.75, max(ys) + 0.62)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.spines["left"].set_visible(False)
        handles = [mpatches.Patch(facecolor=STAGE_COL[k], edgecolor="none", label=name) for k, name in STAGES]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(STAGES), frameon=False,
                   handlelength=0.9, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.15)
        fig.subplots_adjust(left=0.155, right=0.985, top=0.86, bottom=0.2)
        save_print(fig, "fig2_stages")
        plt.close(fig)


FIG3_STEPS = [("B0_light", "Baseline"), ("O2_light", "+ O2\nthreads"), ("FINAL_light", "+ O1\nISP resize")]


def fig3():
    """Level A staircase: baseline -> +O2 -> +O1. Baseline and final from the final confirmation run; O2 alone
    only exists in the Phase 3 session. O4 and O3 were tested and reverted (caption)."""
    s, s3 = summary(), summary("phase3")
    rows = [s["B0_light"], s3["O2_light"], s.get("FINAL_light") or s3["O2O1_light"]]
    print("[plots] fig3 steps from " + ", ".join(f"{r['phase']}/{r['variant']}" for r in rows))
    ceiling = val(s[f"1D_ceiling_{MODE}"], "fps_mean")
    labs = [lab for _, lab in FIG3_STEPS]
    x = list(range(len(rows)))
    cols = [GREY] * (len(rows) - 1) + [STRONG]
    fps = [val(r, "fps_mean") for r in rows]
    lat = [val(r, "latency_mean_ms_mean") for r in rows]
    p99 = [val(r, "latency_p99_ms_mean") for r in rows]
    with big_rc():
        fig, (ax_f, ax_l) = plt.subplots(1, 2, figsize=(12.5, 3.7), gridspec_kw={"width_ratios": [1, 1]})
        ax_f.bar(x, fps, width=0.62, color=cols, yerr=[val(r, "fps_sd") for r in rows], ecolor=INK2, capsize=2)
        for xi, v in zip(x, fps):
            ax_f.text(xi, v - 2, f"{v:.1f}", ha="center", va="top", color="white", fontsize=BIG)
        ax_f.text(x[-1], fps[-1] - 11, f"+{pct(fps[0], fps[-1]):.0f}%", ha="center", va="top", color="white",
                  fontsize=BIG, fontweight="bold")
        ax_f.axhline(ceiling, color=INK, lw=1.5, ls="--")
        ax_f.text(-0.45, ceiling + 2, f"camera ceiling {ceiling:.0f} FPS", color=INK, fontsize=BIG,
                  ha="left", va="bottom")
        ax_f.set_ylabel("FPS")
        ax_f.set_ylim(0, 68)
        ax_f.set_yticks([0, 20, 40, 60])
        # right: bars = mean latency, black ticks = p99
        ax_l.bar(x, lat, width=0.62, color=cols, yerr=[val(r, "latency_mean_ms_sd") for r in rows],
                 ecolor=INK2, capsize=2, label="mean")
        ax_l.scatter(x, p99, marker="_", s=2600, linewidths=3.5, color=INK, zorder=3, label="p99")
        for xi, v, p in zip(x, lat, p99):
            ax_l.text(xi, v - 2, f"{v:.1f}", ha="center", va="top", color="white", fontsize=BIG)
            ax_l.text(xi, p + 1.5, f"{p:.1f}", ha="center", va="bottom", color=INK, fontsize=BIG)
        ax_l.text(x[-1], lat[-1] - 13, f"−{-pct(lat[0], lat[-1]):.0f}%", ha="center", va="top",
                  color="white", fontsize=BIG, fontweight="bold")
        ax_l.set_ylabel("Latency (ms)")
        ax_l.set_ylim(0, 92)
        ax_l.set_yticks([0, 25, 50, 75])
        ax_l.legend(loc="upper right", frameon=False, ncol=2, handlelength=1.0, handletextpad=0.4,
                    columnspacing=0.8, borderaxespad=0.0, markerscale=0.45)
        for ax in (ax_f, ax_l):
            ax.set_xticks(x)
            ax.set_xticklabels(labs, linespacing=1.0)
            ax.get_xticklabels()[-1].set_color(STRONG)
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.5, len(rows) - 0.5)
            ax.grid(axis="y", color="#e6e6e6", lw=1)
            ax.set_axisbelow(True)
        fig.subplots_adjust(left=0.075, right=0.995, top=0.97, bottom=0.25, wspace=0.28)
        save_print(fig, "fig3_staircase")
        plt.close(fig)


def glob_exists(variant):
    import glob
    return bool(glob.glob(os.path.join(DATA, "raw", "*", variant, "run_*.csv")))


if __name__ == "__main__":
    figs = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig3d": fig3d}
    for name in (sys.argv[1:] or ["all"]):
        for f in (figs.values() if name == "all" else [figs[name]]):
            f()
