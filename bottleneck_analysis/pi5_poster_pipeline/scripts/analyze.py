#!/usr/bin/env python3
"""Raw CSVs -> data/runs.csv (one row per run) and data/summary.csv (mean, sd across repeats per variant).

Only runs with status "ok" in data/raw/<phase>/batch_log.csv are used (failed / throttled runs are listed
but excluded). Variant kind is taken from the folder name:
  1B_*        hailortcli benchmark CSV: streaming fps, hw_only fps, hw latency
  1D_*        camera_ceiling.py: delivered fps, camera fps from sensor-timestamp spacing, spacing jitter
  1C_*        cpu_thread_sweep.py: fps, latency stats, inference ms, dets/image
  otherwise   pipeline.py: delivered fps, e2e latency stats, camera fps, distinct frames, stage means
Definitions follow PROTOCOL.md §2.4.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def read_csv(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    def num(v):
        try:
            return float(v) if v != "" else np.nan
        except ValueError:
            return np.nan                                    # text columns (e.g. hailortcli net_name)
    return {k: np.array([num(r[k]) for r in rows]) for k in rows[0]}


def lat_stats(prefix, ms):
    return {f"{prefix}_mean_ms": ms.mean(), f"{prefix}_sd_ms": ms.std(ddof=1),
            f"{prefix}_p50_ms": np.percentile(ms, 50), f"{prefix}_p95_ms": np.percentile(ms, 95),
            f"{prefix}_p99_ms": np.percentile(ms, 99)}


def npu_only(path):
    d = read_csv(path)
    return {"fps": d["fps"][0], "hw_only_fps": d["hw_only_fps"][0], "hw_latency_ms": d["hw_latency"][0]}


def ceiling(path):
    d = read_csv(path)
    got, sen = d["t_got_frame_ns"], d["sensor_ts_ns"]
    sp = np.diff(sen) / 1e6
    return {"fps": (len(got) - 1) / ((got[-1] - got[0]) / 1e9), "camera_fps": 1e3 / sp.mean(),
            "sensor_spacing_ms": sp.mean(), "sensor_spacing_sd_ms": sp.std(ddof=1),
            "receive_spacing_sd_ms": (np.diff(got) / 1e6).std(ddof=1), "frames": len(got)}


def cpu_sweep(path):
    d = read_csv(path)
    t0, t1, t2, t3 = d["t0_ns"], d["t_pre_done_ns"], d["t_infer_done_ns"], d["t_post_done_ns"]
    out = {"fps": len(t0) / ((t3[-1] - t0[0]) / 1e9), "frames": len(t0),
           "pre_mean_ms": ((t1 - t0) / 1e6).mean(), "infer_mean_ms": ((t2 - t1) / 1e6).mean(),
           "post_mean_ms": ((t3 - t2) / 1e6).mean(), "n_dets_mean": d["n_dets"].mean()}
    out.update(lat_stats("latency", (t3 - t0) / 1e6))
    return out


def pipeline(path):
    d = read_csv(path)
    meta = json.load(open(path[:-4] + ".json"))
    sen, sink = d["sensor_ts_ns"], d["t_sink_done_ns"]
    n = len(sink)
    sp = np.diff(np.unique(sen)) / 1e6
    cam_period = np.median(sp) if len(sp) else np.nan        # median spacing = one camera frame period
    # camera frames that existed between the first and last processed frame (needs measured period)
    cam_frames = (sen.max() - sen.min()) / 1e6 / cam_period + 1
    out = {"fps": (n - 1) / ((sink[-1] - sink[0]) / 1e9), "frames": n,
           "distinct_sensor_ts": len(np.unique(sen)), "camera_frames_in_window": cam_frames,
           "camera_period_ms": cam_period,
           "frames_skipped_frac": 1 - len(np.unique(sen)) / cam_frames,
           "n_dets_mean": d["n_dets"].mean(), "top_conf_mean": d["top_conf"].mean(),
           "sink": meta["args"]["sink"], "instrument": meta["args"]["instrument"]}
    out.update(lat_stats("latency", (sink - sen) / 1e6))
    if meta["args"]["instrument"] == "heavy":
        stages = {"capture_wait": d["t_got_frame_ns"] - sen, "pre": d["t_pre_done_ns"] - d["t_got_frame_ns"],
                  "queue_to_npu": d["t_infer_submit_ns"] - d["t_pre_done_ns"],
                  "npu": d["t_infer_done_ns"] - d["t_infer_submit_ns"],
                  "post": d["t_post_done_ns"] - d["t_infer_done_ns"],
                  "draw_sink": sink - d["t_post_done_ns"]}
        for k, v in stages.items():
            v = v / 1e6
            out[f"st_{k}_mean_ms"], out[f"st_{k}_sd_ms"], out[f"st_{k}_p99_ms"] = \
                v.mean(), v.std(ddof=1), np.percentile(v, 99)
        out["npu_busy_frac"] = out["st_npu_mean_ms"] / (1e3 / out["fps"])
    return out


def kind(variant):
    for p, f, ext in (("1B_", npu_only, ".csv"), ("1D_", ceiling, ".csv"), ("1C_", cpu_sweep, ".csv")):
        if variant.startswith(p):
            return f
    return pipeline


def main():
    runs = []
    for blog in sorted(glob.glob(os.path.join(DATA, "raw", "*", "batch_log.csv"))):
        phase = os.path.basename(os.path.dirname(blog))
        with open(blog) as f:
            for r in csv.DictReader(f):
                path = os.path.join(DATA, "raw", phase, r["variant"], f"run_{r['run']}.csv")
                row = {"phase": phase, "variant": r["variant"], "run": int(r["run"]), "status": r["status"],
                       "temp_before_c": r["temp_before_c"], "throttled_after": r["throttled_after"]}
                if r["status"] == "ok" and os.path.exists(path):
                    try:
                        row.update(kind(r["variant"])(path))
                    except Exception as e:  # noqa: BLE001
                        row["status"] = f"analysis_error: {e}"
                runs.append(row)
    if not runs:
        sys.exit("no runs found")
    keys = list(dict.fromkeys(k for r in runs for k in r))
    with open(os.path.join(DATA, "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(runs)

    summary = []
    for (phase, variant) in dict.fromkeys((r["phase"], r["variant"]) for r in runs):
        ok = [r for r in runs if r["phase"] == phase and r["variant"] == variant and r["status"] == "ok"]
        s = {"phase": phase, "variant": variant, "n_ok": len(ok),
             "n_excluded": sum(1 for r in runs if r["phase"] == phase and r["variant"] == variant) - len(ok)}
        num = [k for k in keys if ok and all(isinstance(r.get(k), (int, float, np.floating)) for r in ok)
               and k not in ("run",)]
        for k in num:
            v = np.array([r[k] for r in ok], float)
            s[f"{k}_mean"] = v.mean()
            s[f"{k}_sd"] = v.std(ddof=1) if len(v) > 1 else np.nan
        if ok and "fps_mean" in s and s["fps_mean"]:
            s["fps_cv_pct"] = 100 * s["fps_sd"] / s["fps_mean"]
            s["needs_5_repeats"] = s["fps_cv_pct"] > 5
        summary.append(s)
    skeys = list(dict.fromkeys(k for s in summary for k in s))
    with open(os.path.join(DATA, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=skeys)
        w.writeheader()
        for s in summary:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v) for k, v in s.items()})
    print(f"[analyze] {len(runs)} runs -> data/runs.csv, {len(summary)} variants -> data/summary.csv")


if __name__ == "__main__":
    main()
