#!/usr/bin/env python3
"""Phase 1C: YOLOv11n on the Pi 5 CPU, fixed input images, one thread count per process.

PROTOCOL.md §4 1C (fallback Level D). Two backends with identical pre/post-processing, so only the inference
engine differs:
  torch  Ultralytics yolo11n.pt, raw nn.Module forward in FP32 (same backend as the May 2026 report)
  ncnn   yolo11n_ncnn_model (NCNN's default FP16 arithmetic), the realistic optimized CPU runtime
Every thread pool is capped to --threads before the libraries are imported (OMP/OPENBLAS/MKL env vars,
torch.set_num_threads, cv2.setNumThreads, ncnn opt.num_threads).

Per iteration (one image, cycling through the inputs): letterbox -> inference -> decode + NMS.
Writes <out>.csv (measured iterations: t0, t_pre, t_infer, t_post, n_dets) and <out>.json.
"""
import argparse
import os
import sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--backend", choices=["torch", "ncnn"], required=True)
p.add_argument("--threads", type=int, required=True)
p.add_argument("--duration", type=float, default=60.0)
p.add_argument("--warmup", type=float, default=10.0)
p.add_argument("--out", required=True, help="output path without extension")
a = p.parse_args()
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = str(a.threads)

import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

cv2.setNumThreads(a.threads)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
CPU_MODELS = os.path.join(REPO, "aiml_models", "pre-built_models", "vision", "object_detection", "cpu")
INPUTS = [os.path.join(HERE, "..", "data", "inputs", f) for f in ("bus.jpg", "zidane.jpg")]
IMGSZ = 640
mono = time.monotonic_ns


def letterbox(frame):
    h, w = frame.shape[:2]
    s = min(IMGSZ / w, IMGSZ / h)
    nw, nh = round(w * s), round(h * s)
    top, left = (IMGSZ - nh) // 2, (IMGSZ - nw) // 2
    img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    img = cv2.copyMakeBorder(img, top, IMGSZ - nh - top, left, IMGSZ - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), s, left, top


def decode(out, scale, left, top, w, h, conf_th=0.25, iou_th=0.45):
    """out: (84, 8400) raw YOLO11 head -> number of boxes after class-aware NMS."""
    boxes, scores = out[:4], out[4:]
    anchor = np.nonzero(scores.max(0) >= conf_th)[0]
    if len(anchor) == 0:
        return 0
    cls = scores[:, anchor].argmax(0)
    conf = scores[cls, anchor]
    cx, cy, bw, bh = (boxes[i, anchor] for i in range(4))
    x1 = np.clip((cx - bw / 2 - left) / scale, 0, w)
    y1 = np.clip((cy - bh / 2 - top) / scale, 0, h)
    x2 = np.clip((cx + bw / 2 - left) / scale, 0, w)
    y2 = np.clip((cy + bh / 2 - top) / scale, 0, h)
    off = cls.astype(np.float32) * 4096.0
    rects = np.stack([x1 + off, y1 + off, x2 - x1, y2 - y1], 1).tolist()
    return len(np.array(cv2.dnn.NMSBoxes(rects, conf.tolist(), conf_th, iou_th)).reshape(-1))


if a.backend == "torch":
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    model = YOLO(os.path.join(CPU_MODELS, "yolo11n.pt")).model.float().eval()
    version = f"torch {torch.__version__}"

    def infer(rgb):
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        with torch.inference_mode():
            y = model(x)
        y = y[0] if isinstance(y, (list, tuple)) else y
        return y[0].numpy()
else:
    import ncnn
    net = ncnn.Net()
    net.opt.num_threads = a.threads
    d = os.path.join(CPU_MODELS, "yolo11n_ncnn_model")
    net.load_param(os.path.join(d, "model.ncnn.param"))
    net.load_model(os.path.join(d, "model.ncnn.bin"))
    version = f"ncnn {ncnn.__version__}"

    def infer(rgb):
        mat = ncnn.Mat.from_pixels(rgb, ncnn.Mat.PixelType.PIXEL_RGB, IMGSZ, IMGSZ)
        mat.substract_mean_normalize([0, 0, 0], [1 / 255.0] * 3)
        with net.create_extractor() as ex:
            ex.input("in0", mat)
            _, out = ex.extract("out0")
        return np.array(out).reshape(84, -1)


for ext in (".csv", ".json"):
    if os.path.exists(a.out + ext):
        sys.exit(f"[cpu_sweep] {a.out + ext} exists; raw data is never overwritten")
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
images = [cv2.imread(f) for f in INPUTS]
if any(im is None for im in images):
    sys.exit(f"[cpu_sweep] missing input images {INPUTS}")

nmax = int((a.warmup + a.duration) * 200) + 100
ts = np.zeros((nmax, 4), np.int64)
ndet = np.zeros(nmax, np.int32)
temp_start = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
t_start = mono()
t_meas = t_start + int(a.warmup * 1e9)
t_end = t_meas + int(a.duration * 1e9)
i = 0
while i < nmax:
    t0 = mono()
    if t0 >= t_end:
        break
    img = images[i % len(images)]
    rgb, s, left, top = letterbox(img)
    t1 = mono()
    out = infer(rgb)
    t2 = mono()
    ndet[i] = decode(out, s, left, top, img.shape[1], img.shape[0])
    ts[i] = (t0, t1, t2, mono())
    i += 1
temp_end = subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
throttled = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip()

m = ts[:i, 0] >= t_meas
t, nd = ts[:i][m], ndet[:i][m]
with open(a.out + ".csv", "w") as f:
    f.write("iter,t0_ns,t_pre_done_ns,t_infer_done_ns,t_post_done_ns,n_dets\n")
    for k, (r, n) in enumerate(zip(t, nd)):
        f.write(f"{k},{r[0]},{r[1]},{r[2]},{r[3]},{n}\n")
meta = {"args": vars(a), "backend_version": version, "inputs": [os.path.basename(x) for x in INPUTS],
        "torch_threads": None, "temp_start": temp_start, "temp_end": temp_end, "throttled": throttled,
        "iterations_measured": int(m.sum())}
if a.backend == "torch":
    meta["torch_threads"] = [torch.get_num_threads(), torch.get_num_interop_threads()]
with open(a.out + ".json", "w") as f:
    json.dump(meta, f, indent=2)
if len(t) > 1:
    lat = (t[:, 3] - t[:, 0]) / 1e6
    fps = len(t) / ((t[-1, 3] - t[0, 0]) / 1e9)
    print(f"[cpu_sweep] {a.backend} threads={a.threads}: {len(t)} iters, {fps:.2f} fps, latency mean "
          f"{lat.mean():.1f} ms (infer {((t[:, 2] - t[:, 1]) / 1e6).mean():.1f}), dets {nd.mean():.1f}, "
          f"{temp_start} -> {temp_end}, {throttled}", flush=True)
