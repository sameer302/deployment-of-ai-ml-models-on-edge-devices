#!/usr/bin/env python3
"""Phase 1D: camera ceiling. Capture only (no inference) in one sensor mode, same camera settings as
pipeline.py (RGB888 main stream at the mode size, AE off, ExposureTime/AnalogueGain fixed,
FrameDurationLimits = mode minimum, default buffer count). Each frame is copied out (make_array) as the
pipeline does. Writes <out>.csv (sensor_ts_ns, t_got_frame_ns per measured frame) and <out>.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--mode", required=True, help="sensor mode WxH")
p.add_argument("--duration", type=float, default=60.0)
p.add_argument("--warmup", type=float, default=10.0)
p.add_argument("--exposure-us", type=int, default=15000)
p.add_argument("--gain", type=float, default=6.5)
p.add_argument("--out", required=True)
a = p.parse_args()
for ext in (".csv", ".json"):
    if os.path.exists(a.out + ext):
        sys.exit(f"[ceiling] {a.out + ext} exists; raw data is never overwritten")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

from picamera2 import Picamera2  # noqa: E402

mono = time.monotonic_ns
w, h = (int(v) for v in a.mode.lower().split("x"))
cam = Picamera2(0)
cfg = cam.create_video_configuration(main={"size": (w, h), "format": "RGB888"},
                                     sensor={"output_size": (w, h), "bit_depth": 10})
cam.configure(cfg)
fd_min = cam.camera_controls["FrameDurationLimits"][0]
exp = min(a.exposure_us, fd_min - 100)
cam.set_controls({"AeEnable": False, "ExposureTime": exp, "AnalogueGain": a.gain,
                  "FrameDurationLimits": (fd_min, fd_min)})
nmax = int((a.warmup + a.duration + 5) * 70)
ts = np.zeros((nmax, 2), np.int64)
temp_start = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
cam.start()
t_start = mono()
t_meas = t_start + int(a.warmup * 1e9)
t_end = t_meas + int(a.duration * 1e9)
i = 0
first = {}
while i < nmax:
    req = cam.capture_request()
    frame = req.make_array("main")
    md = req.get_metadata()
    req.release()
    t = mono()
    ts[i] = (md["SensorTimestamp"], t)
    if not first:
        first = {k: md.get(k) for k in ("ExposureTime", "AnalogueGain", "FrameDuration", "ScalerCrop")}
    i += 1
    if t >= t_end:
        break
cam.stop()
cam.close()
throttled = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip()

t = ts[:i][ts[:i, 1] >= t_meas]
with open(a.out + ".csv", "w") as f:
    f.write("frame_idx,sensor_ts_ns,t_got_frame_ns\n")
    for k, r in enumerate(t):
        f.write(f"{k},{r[0]},{r[1]}\n")
meta = {"args": vars(a), "exposure_us_used": exp, "frame_duration_limit_us": fd_min,
        "buffer_count": cfg["buffer_count"], "first_frame_metadata": first, "temp_start": temp_start,
        "throttled": throttled, "frames_measured": int(len(t)), "frame_shape": list(frame.shape)}
with open(a.out + ".json", "w") as f:
    json.dump(meta, f, indent=2, default=str)
if len(t) > 1:
    fps = (len(t) - 1) / ((t[-1, 1] - t[0, 1]) / 1e9)
    sp = np.diff(t[:, 0]) / 1e6
    print(f"[ceiling] {a.mode}: {fps:.2f} fps delivered, sensor spacing {sp.mean():.2f} +- {sp.std():.3f} ms "
          f"(limit {fd_min} us), {throttled}", flush=True)
