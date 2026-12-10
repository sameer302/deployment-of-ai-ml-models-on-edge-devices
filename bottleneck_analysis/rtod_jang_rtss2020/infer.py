#!/usr/bin/env python3
"""R-TOD (Jang et al., RTSS 2020) style timing of a live camera -> YOLO -> display pipeline on a Pi 5.

Pipeline: Picamera2 (camera 0) -> preprocessing (letterbox, RGB, normalise) -> YOLO11n on NCNN
-> postprocessing (decode + NMS) -> draw boxes -> OpenCV window (or --no-display).

Timestamps per displayed frame (all CLOCK_MONOTONIC, ns; see NOTES.md section 6):
  t1  SensorTimestamp from the frame metadata (start of sensor readout)
  t2  capture_request() returned (frame received by the script)
  t3  preprocessing done
  t4  inference done (includes --extra-delay-ms)
  t5  postprocessing done
  t6  frame shown (after imshow + waitKey); equals t5 with --no-display
With --parallel-fetch, frame k+1 is fetched in a background thread while frame k is processed (the
structure of the Darknet demo used by the paper); otherwise each cycle is fetch -> process, in series.
Derived: cycle_time_ms = t6 - previous t6, fps, e2e_latency_ms = t6 - t1, per-stage times.

Stops on Ctrl+C / SIGINT / SIGTERM (or 'q' in the window) and then writes one CSV.
"""
import argparse
import csv
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cv2
import ncnn
import numpy as np
from picamera2 import Picamera2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_MODEL = os.path.join(REPO, "aiml_models", "pre-built_models", "vision", "object_detection",
                             "cpu", "yolo11n_ncnn_model")
IMGSZ = 640

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
        "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
        "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
        "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
        "teddy bear", "hair drier", "toothbrush"]


# --- pre/post-processing, copied from lecture/bench/bench.py (speed mode) ---------------------------
def letterbox(frame):
    """Resize keeping aspect ratio, pad to 640x640 with grey 114. Returns padded BGR, scale, left, top."""
    h, w = frame.shape[:2]
    s = min(IMGSZ / w, IMGSZ / h)
    nw, nh = round(w * s), round(h * s)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (IMGSZ - nh) // 2, (IMGSZ - nw) // 2
    padded = cv2.copyMakeBorder(resized, top, IMGSZ - nh - top, left, IMGSZ - nw - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, s, left, top


def decode_yolo(out, scale, left, top, orig_w, orig_h, conf_th, iou_th, max_det=300):
    """out: (84, 8400) raw YOLO11 head -> (N, 6) x1, y1, x2, y2, conf, cls in original pixels."""
    boxes, scores = out[:4], out[4:]
    anchor = np.nonzero(scores.max(0) >= conf_th)[0]
    if len(anchor) == 0:
        return np.zeros((0, 6), np.float32)
    cls = scores[:, anchor].argmax(0)
    conf = scores[cls, anchor]
    cx, cy, bw, bh = (boxes[i, anchor] for i in range(4))
    x1 = np.clip((cx - bw / 2 - left) / scale, 0, orig_w)
    y1 = np.clip((cy - bh / 2 - top) / scale, 0, orig_h)
    x2 = np.clip((cx + bw / 2 - left) / scale, 0, orig_w)
    y2 = np.clip((cy + bh / 2 - top) / scale, 0, orig_h)
    off = cls.astype(np.float32) * 4096.0          # class-aware NMS
    rects = np.stack([x1 + off, y1 + off, x2 - x1, y2 - y1], 1).tolist()
    idx = np.array(cv2.dnn.NMSBoxes(rects, conf.tolist(), conf_th, iou_th)).reshape(-1)[:max_det]
    return np.stack([x1, y1, x2, y2, conf, cls.astype(np.float32)], 1)[idx].astype(np.float32)


def draw(frame, dets):
    for x1, y1, x2, y2, conf, cls in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
        cv2.putText(frame, f"{COCO[int(cls)]} {conf:.2f}", (p1[0], max(p1[1] - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)


# --- set-up -------------------------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help="NCNN model folder (model.ncnn.param/.bin)")
    p.add_argument("--resolution", default="640x480", help="camera output WxH (default 640x480)")
    p.add_argument("--fps", type=float, default=30.0, help="camera frame rate (fixed FrameDurationLimits)")
    p.add_argument("--buffer-count", type=int, default=None,
                   help="Picamera2 buffer_count (default: Picamera2's video default, 6)")
    p.add_argument("--no-queue", action="store_true",
                   help="Picamera2 queue=False: never hand out a frame that finished before the request")
    p.add_argument("--on-demand", action="store_true",
                   help="R-TOD on-demand capture: queue=False + capture_request(flush=True), i.e. wait for "
                        "a frame whose exposure started after the request")
    p.add_argument("--parallel-fetch", action="store_true",
                   help="fetch the next frame in a background thread while the current one is processed "
                        "(Darknet demo structure, as in the paper); default is serial")
    p.add_argument("--extra-delay-ms", type=float, default=0.0,
                   help="sleep added to the inference stage (simulates a slower detector)")
    p.add_argument("--threads", type=int, default=4, help="NCNN threads (default 4)")
    p.add_argument("--fp32", action="store_true", help="NCNN FP32 instead of NCNN's default FP16 arithmetic")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--no-display", action="store_true", help="skip drawing and the window (t6 = t5)")
    p.add_argument("--fullscreen", action="store_true")
    p.add_argument("--tag", default=None, help="label for this variant in the file name and CSV")
    p.add_argument("--out-dir", default="logs", help="CSV folder (default logs/, next to this script)")
    return p.parse_args()


def variant_tag(a):
    if a.tag:
        return a.tag
    parts = ["ondemand" if a.on_demand else ("noqueue" if a.no_queue else "default")]
    if a.parallel_fetch:
        parts.append("par")
    if a.buffer_count is not None:
        parts.append(f"bc{a.buffer_count}")
    if a.fps != 30.0:
        parts.append(f"fps{a.fps:g}")
    if a.extra_delay_ms:
        parts.append(f"delay{a.extra_delay_ms:g}")
    if a.fp32:
        parts.append("fp32")
    if a.no_display:
        parts.append("nodisp")
    return "_".join(parts)


def make_net(model_dir, threads, fp32):
    net = ncnn.Net()
    net.opt.num_threads = threads
    if fp32:
        net.opt.use_fp16_packed = net.opt.use_fp16_storage = net.opt.use_fp16_arithmetic = False
    net.load_param(os.path.join(model_dir, "model.ncnn.param"))
    net.load_model(os.path.join(model_dir, "model.ncnn.bin"))
    return net


def unique_path(out_dir, name):
    path = os.path.join(out_dir, name + ".csv")
    n = 1
    while os.path.exists(path):                      # never overwrite an earlier run
        path = os.path.join(out_dir, f"{name}_{n}.csv")
        n += 1
    return path


def ms(a, b):
    return round((b - a) / 1e6, 3)


def main():
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    a = parse_args()
    w, h = (int(v) for v in a.resolution.lower().split("x"))
    tag = variant_tag(a)
    queue = not (a.no_queue or a.on_demand)

    run = os.environ.get("PROFILER_RUN", "manual")
    out_dir = a.out_dir if os.path.isabs(a.out_dir) else os.path.join(HERE, a.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    path = unique_path(out_dir, f"rtod_{tag}_run{run}_{datetime.now():%Y-%m-%d_%H-%M-%S}")

    net = make_net(a.model, a.threads, a.fp32)

    cam = Picamera2(0)
    period_us = int(round(1e6 / a.fps))
    kw = {"buffer_count": a.buffer_count} if a.buffer_count is not None else {}
    cfg = cam.create_video_configuration(main={"size": (w, h), "format": "RGB888"}, queue=queue,
                                         controls={"FrameDurationLimits": (period_us, period_us)}, **kw)
    cam.configure(cfg)
    print(f"[rtod] variant={tag} size={w}x{h} fps={a.fps:g} buffer_count={cfg['buffer_count']} "
          f"queue={queue} on_demand={a.on_demand} extra_delay_ms={a.extra_delay_ms:g} "
          f"ncnn={'fp32' if a.fp32 else 'fp16'} threads={a.threads} "
          f"fetch={'parallel' if a.parallel_fetch else 'serial'}", flush=True)

    win = "R-TOD timing (q to quit)"
    if not a.no_display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        if a.fullscreen:
            cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def fetch():
        t0 = time.monotonic_ns()                                      # request issued
        req = cam.capture_request(flush=True) if a.on_demand else cam.capture_request()
        t2 = time.monotonic_ns()
        frame = req.make_array("main")                                # copy out of the camera buffer
        md = req.get_metadata()
        req.release()                                                 # hand the buffer back at once
        return t0, t2, frame, md

    rows = []
    prev_t1 = prev_t6 = None
    clock_warned = False
    pool = ThreadPoolExecutor(max_workers=1) if a.parallel_fetch else None
    cam.start()
    try:
        nxt = pool.submit(fetch) if pool else None
        while True:
            tb = time.monotonic_ns()
            if pool:                     # Darknet-style: frame k+1 is fetched while frame k is processed
                t0, t2, frame, md = nxt.result()
                nxt = pool.submit(fetch)
            else:                        # serial: fetch, then process
                t0, t2, frame, md = fetch()
            tk = time.monotonic_ns()                                  # loop takes the frame
            blocked_ns = tk - tb                                      # time the loop waited for a frame
            t1 = md["SensorTimestamp"]
            if not clock_warned and not (0 < t2 - t1 < 1_000_000_000):
                print(f"[rtod] WARNING: t2 - t1 = {(t2 - t1) / 1e6:.1f} ms; SensorTimestamp may not be "
                      f"CLOCK_MONOTONIC", file=sys.stderr, flush=True)
                clock_warned = True

            padded, s, left, top = letterbox(frame)
            rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
            mat = ncnn.Mat.from_pixels(rgb, ncnn.Mat.PixelType.PIXEL_RGB, IMGSZ, IMGSZ)
            mat.substract_mean_normalize([0, 0, 0], [1 / 255.0] * 3)
            t3 = time.monotonic_ns()

            with net.create_extractor() as ex:
                ex.input("in0", mat)
                _, out = ex.extract("out0")
            out = np.array(out).reshape(84, -1)
            if a.extra_delay_ms:
                time.sleep(a.extra_delay_ms / 1000.0)
            t4 = time.monotonic_ns()

            dets = decode_yolo(out, s, left, top, w, h, a.conf, a.iou)
            t5 = time.monotonic_ns()

            if a.no_display:
                t6 = t5
            else:
                draw(frame, dets)
                cv2.imshow(win, frame)
                key = cv2.waitKey(1) & 0xFF
                t6 = time.monotonic_ns()
                if key == ord("q"):
                    raise KeyboardInterrupt

            fd = md.get("FrameDuration")
            row = {
                "timestamp": datetime.now().isoformat(),
                "variant": tag,
                "frame": len(rows),
                "t0_request_ns": t0, "t1_sensor_ns": t1, "t2_received_ns": t2, "tk_taken_ns": tk, "t3_preprocessed_ns": t3,
                "t4_inferred_ns": t4, "t5_postprocessed_ns": t5, "t6_shown_ns": t6,
                "cycle_time_ms": ms(prev_t6, t6) if prev_t6 else "",
                "fps": round(1e9 / (t6 - prev_t6), 3) if prev_t6 else "",
                "e2e_latency_ms": ms(t1, t6),
                "wait_ms": ms(t0, t2),
                "loop_blocked_ms": round(blocked_ns / 1e6, 3),
                "frame_age_at_receive_ms": ms(t1, t2),
                "held_before_processing_ms": ms(t2, tk),               # ~0 serial; ~1 cycle with prefetch
                "preprocess_ms": ms(tk, t3),
                "inference_ms": ms(t3, t4),
                "postprocess_ms": ms(t4, t5),
                "display_ms": ms(t5, t6),
                "sensor_frames_skipped": (round((t1 - prev_t1) / (fd * 1000)) - 1) if prev_t1 and fd else "",
                "exposure_us": md.get("ExposureTime", ""),
                "frame_duration_us": fd if fd is not None else "",
                "analogue_gain": round(md.get("AnalogueGain", 0.0), 3),
                "detections": len(dets),
            }
            rows.append(row)
            prev_t1, prev_t6 = t1, t6
    except KeyboardInterrupt:
        pass
    finally:
        if pool:
            pool.shutdown(wait=True)                                  # let a pending fetch finish first
        try:
            cam.stop()
            cam.close()
        except Exception:
            pass
        if not a.no_display:
            cv2.destroyAllWindows()
        fields = list(rows[0].keys()) if rows else ["timestamp"]
        with open(path, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(rows)
        print(f"[rtod] Saved {len(rows)} rows to {path}", flush=True)
        steady = rows[5:]                                             # skip warm-up frames
        cyc = [r["cycle_time_ms"] for r in steady if r["cycle_time_ms"] != ""]
        if cyc:
            e2e = [r["e2e_latency_ms"] for r in steady]
            print(f"[rtod] frames 5+: mean cycle {np.mean(cyc):.1f} ms ({1000 / np.mean(cyc):.2f} fps), "
                  f"mean e2e {np.mean(e2e):.1f} ms, e2e/cycle {np.mean(e2e) / np.mean(cyc):.2f}", flush=True)


if __name__ == "__main__":
    main()
