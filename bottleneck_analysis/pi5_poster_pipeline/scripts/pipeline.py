#!/usr/bin/env python3
"""Live camera -> YOLOv11n (Hailo-8L HEF) -> boxes -> sink, one code path, variants chosen by flags.

PROTOCOL.md §3. The model, HEF, input size (640x640) and batch size (1) never change; only the pipeline does.

Stages and per-frame timestamps (time.monotonic_ns, same clock as Picamera2's SensorTimestamp):
  sensor_ts       frame start (SensorTimestamp metadata)
  t_got_frame     frame copied out of the camera buffer, buffer released
  t_pre_done      letterbox to 640x640 + BGR->RGB done
  t_infer_submit  frame handed to HailoRT
  t_infer_done    HailoRT returned the result (sync) / completion callback fired (async)
  t_post_done     NMS output parsed, boxes mapped back to the frame
  t_sink_done     boxes drawn and the frame shown (display) or discarded (headless)
Light pass (--instrument light) records only sensor_ts and t_sink_done (other columns 0).

Variants:
  --resize cpu|isp         cpu: camera outputs the full mode size, OpenCV resizes (B0).
                           isp: camera ISP outputs the letterboxed size (e.g. 640x480), CPU only pads (O1).
  --threads single|pipelined  single: everything in one loop (B0). pipelined: capture+pre thread ->
                           inference thread -> post+sink on the main thread, queues of --qsize (O2).
  --npu sync|async         async (O3, needs pipelined): run_async with up to --inflight frames in flight.
  --buffers N              Picamera2 buffer_count (default: Picamera2's video default, 6).
  --latest-only            capture->inference link is a one-slot "newest frame wins" buffer (O4).

Writes <out>.csv (measured frames only, warm-up dropped) and <out>.json (config, camera values, temps,
throttling, counts). Never overwrites. Nothing is written or printed inside the measured loop.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from functools import partial

os.environ.setdefault("DISPLAY", ":0")
os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_HEF = os.path.join(REPO, "aiml_models", "pre-built_models", "vision", "object_detection",
                           "hailo8l_npu", "yolov11n.hef")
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

# timestamp columns of the int64 array (frame_idx is the row number)
SENSOR, GOT, PRE, SUBMIT, INFER, POST, SINK = range(7)
CSV_COLS = ["frame_idx", "sensor_ts_ns", "t_got_frame_ns", "t_pre_done_ns", "t_infer_submit_ns",
            "t_infer_done_ns", "t_post_done_ns", "t_sink_done_ns", "n_dets", "top_conf"]
mono = time.monotonic_ns


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hef", default=DEFAULT_HEF)
    p.add_argument("--mode", default="1296x972", help="sensor mode (output size) WxH")
    p.add_argument("--resize", choices=["cpu", "isp"], default="cpu")
    p.add_argument("--threads", choices=["single", "pipelined"], default="single")
    p.add_argument("--npu", choices=["sync", "async"], default="sync")
    p.add_argument("--inflight", type=int, default=2, help="frames in flight on the NPU (--npu async)")
    p.add_argument("--qsize", type=int, default=2, help="queue size between threads (pipelined)")
    p.add_argument("--buffers", type=int, default=None, help="Picamera2 buffer_count")
    p.add_argument("--latest-only", action="store_true")
    p.add_argument("--sink", choices=["display", "headless"], default="display")
    p.add_argument("--instrument", choices=["light", "heavy"], default="heavy")
    p.add_argument("--duration", type=float, default=60.0, help="measured seconds")
    p.add_argument("--warmup", type=float, default=10.0, help="discarded seconds before measuring")
    p.add_argument("--exposure-us", type=int, default=15000)
    p.add_argument("--gain", type=float, default=6.5)
    p.add_argument("--conf", type=float, default=0.25, help="score threshold for counting/drawing boxes")
    p.add_argument("--save-frame", default=None, help="write the last annotated frame to this image")
    p.add_argument("--out", required=True, help="output path without extension (.csv and .json added)")
    a = p.parse_args()
    if a.npu == "async" and a.threads != "pipelined":
        p.error("--npu async needs --threads pipelined")
    if a.latest_only and a.threads != "pipelined":
        p.error("--latest-only needs --threads pipelined")
    return a


def vc(*args):
    try:
        return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"error: {e}"


# --- pre / post-processing ----------------------------------------------------------------------------
class Letterbox:
    """Geometry of fitting a WxH frame into 640x640 (keep aspect, pad grey 114)."""

    def __init__(self, w, h):
        s = min(IMGSZ / w, IMGSZ / h)
        self.nw, self.nh = round(w * s), round(h * s)
        self.top, self.left = (IMGSZ - self.nh) // 2, (IMGSZ - self.nw) // 2
        self.bottom, self.right = IMGSZ - self.nh - self.top, IMGSZ - self.nw - self.left

    def __call__(self, frame, cpu_resize):
        img = cv2.resize(frame, (self.nw, self.nh), interpolation=cv2.INTER_LINEAR) if cpu_resize else frame
        img = cv2.copyMakeBorder(img, self.top, self.bottom, self.left, self.right,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)          # Picamera2 RGB888 is B,G,R in memory


def postprocess(per_class, lb, frame_w, frame_h, conf_th):
    """per_class: HailoRT NMS-by-class output, list of 80 arrays (n, 5) = y0, x0, y1, x1, score in [0, 1]
    of the 640x640 input. Returns (N, 6) x1, y1, x2, y2, score, cls in frame pixels."""
    parts = [np.column_stack([a, np.full(len(a), c, np.float32)]) for c, a in enumerate(per_class) if len(a)]
    if not parts:
        return np.zeros((0, 6), np.float32)
    d = np.concatenate(parts)
    d = d[d[:, 4] >= conf_th]
    sx, sy = frame_w / lb.nw, frame_h / lb.nh                 # letterbox content -> frame pixels
    x1 = np.clip((d[:, 1] * IMGSZ - lb.left) * sx, 0, frame_w)
    y1 = np.clip((d[:, 0] * IMGSZ - lb.top) * sy, 0, frame_h)
    x2 = np.clip((d[:, 3] * IMGSZ - lb.left) * sx, 0, frame_w)
    y2 = np.clip((d[:, 2] * IMGSZ - lb.top) * sy, 0, frame_h)
    return np.column_stack([x1, y1, x2, y2, d[:, 4], d[:, 5]]).astype(np.float32)


def draw(frame, dets):
    for x1, y1, x2, y2, conf, cls in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
        cv2.putText(frame, f"{COCO[int(cls)]} {conf:.2f}", (p1[0], max(p1[1] - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)


class LatestSlot:
    """One-slot buffer: put() overwrites an unread item (counted as dropped), get() takes the newest."""

    def __init__(self):
        self.cv = threading.Condition()
        self.item = None
        self.dropped = 0

    def put(self, item, timeout=None):  # noqa: ARG002 (same signature as queue.Queue.put)
        with self.cv:
            if self.item is not None:
                self.dropped += 1
            self.item = item
            self.cv.notify()

    def get(self, timeout=None):
        with self.cv:
            if self.item is None:
                self.cv.wait(timeout)
            item, self.item = self.item, None
        if item is None:
            raise queue.Empty
        return item


# --- main -----------------------------------------------------------------------------------------------
def main():
    a = parse_args()
    for ext in (".csv", ".json"):
        if os.path.exists(a.out + ext):
            sys.exit(f"[pipeline] {a.out + ext} exists; raw data is never overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    heavy = a.instrument == "heavy"
    pipelined = a.threads == "pipelined"

    from hailo_platform import FormatType, HailoSchedulingAlgorithm, VDevice
    from picamera2 import Picamera2

    # --- NPU -----------------------------------------------------------------------------------------
    params = VDevice.create_params()
    params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
    vdev = VDevice(params)
    im = vdev.create_infer_model(a.hef)
    im.set_batch_size(1)
    im.input().set_format_type(FormatType.UINT8)
    for o in im.outputs:
        o.set_format_type(FormatType.FLOAT32)
    out_name = im.output_names[0]
    out_shape = im.output(out_name).shape
    cim = im.configure()

    def new_bindings(rgb):
        b = cim.create_bindings(output_buffers={out_name: np.empty(out_shape, dtype=np.float32)})
        b.input().set_buffer(rgb)
        return b

    # --- camera --------------------------------------------------------------------------------------
    mw, mh = (int(v) for v in a.mode.lower().split("x"))
    lb = Letterbox(mw, mh)
    main_size = (mw, mh) if a.resize == "cpu" else (lb.nw, lb.nh)
    cam = Picamera2(0)
    kw = {"buffer_count": a.buffers} if a.buffers else {}
    cfg = cam.create_video_configuration(main={"size": main_size, "format": "RGB888"},
                                         sensor={"output_size": (mw, mh), "bit_depth": 10}, **kw)
    cam.configure(cfg)
    fd_min = cam.camera_controls["FrameDurationLimits"][0]
    if a.exposure_us >= fd_min:
        sys.exit(f"[pipeline] exposure {a.exposure_us} us must be shorter than frame duration {fd_min} us")
    cam.set_controls({"AeEnable": False, "ExposureTime": a.exposure_us, "AnalogueGain": a.gain,
                      "FrameDurationLimits": (fd_min, fd_min)})

    win = "pipeline"
    if a.sink == "display":
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)

    # --- preallocated per-frame storage ------------------------------------------------------------------
    nmax = int((a.warmup + a.duration + 5) * 70)              # > 62.5 fps camera maximum
    ts = np.zeros((nmax, 7), np.int64)
    ndet = np.zeros(nmax, np.int32)
    topc = np.zeros(nmax, np.float32)
    counter = [0]
    first_md = {}
    last_frame = [None]
    stop = threading.Event()
    errors = []

    def capture_pre():
        """Capture one frame, copy it out, release the buffer, preprocess. Returns (row, frame, rgb)."""
        req = cam.capture_request()
        frame = req.make_array("main")
        md = req.get_metadata()
        req.release()
        row = counter[0]
        if row >= nmax:
            raise RuntimeError("frame array full")
        counter[0] += 1
        ts[row, SENSOR] = md["SensorTimestamp"]
        if heavy:
            ts[row, GOT] = mono()
        if not first_md:
            first_md.update({k: md.get(k) for k in ("ExposureTime", "AnalogueGain", "DigitalGain",
                                                     "FrameDuration", "ScalerCrop", "Lux")})
            first_md["frame_shape"] = list(frame.shape)
            first_md["recv_minus_sensor_ms"] = (mono() - md["SensorTimestamp"]) / 1e6
        rgb = lb(frame, a.resize == "cpu")
        if heavy:
            ts[row, PRE] = mono()
        return row, frame, rgb

    def infer_sync(row, rgb):
        b = new_bindings(rgb)
        if heavy:
            ts[row, SUBMIT] = mono()
        cim.run([b], 1000)
        if heavy:
            ts[row, INFER] = mono()
        return b

    def post_sink(row, frame, b):
        dets = postprocess(b.output(out_name).get_buffer(), lb, frame.shape[1], frame.shape[0], a.conf)
        ndet[row] = len(dets)
        topc[row] = dets[:, 4].max() if len(dets) else 0.0
        if heavy:
            ts[row, POST] = mono()
        draw(frame, dets)
        if a.sink == "display":
            cv2.imshow(win, frame)
            cv2.waitKey(1)
        ts[row, SINK] = mono()
        last_frame[0] = frame

    temp_start = vc("measure_temp")
    cam.start()
    t_start = mono()
    t_meas = t_start + int(a.warmup * 1e9)
    t_end = t_meas + int(a.duration * 1e9)
    threads = []
    link = None

    try:
        if not pipelined:
            while mono() < t_end:
                row, frame, rgb = capture_pre()
                b = infer_sync(row, rgb)
                post_sink(row, frame, b)
        else:
            link = LatestSlot() if a.latest_only else queue.Queue(maxsize=a.qsize)
            q_out = queue.Queue(maxsize=max(a.qsize, a.inflight + 1))

            def put(q, item):
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        return
                    except queue.Full:
                        continue

            def capture_loop():
                try:
                    while not stop.is_set():
                        put(link, capture_pre())
                except Exception as e:  # noqa: BLE001
                    errors.append(repr(e))
                    stop.set()

            def infer_loop():
                sem = threading.Semaphore(a.inflight)

                def done(completion_info, row, frame, b):
                    if heavy:
                        ts[row, INFER] = mono()
                    if completion_info.exception:
                        errors.append(repr(completion_info.exception))
                        stop.set()
                    else:
                        q_out.put((row, frame, b))      # q_out is larger than the in-flight count
                    sem.release()

                try:
                    while not stop.is_set():
                        try:
                            row, frame, rgb = link.get(timeout=0.1)
                        except queue.Empty:
                            continue
                        if a.npu == "sync":
                            put(q_out, (row, frame, infer_sync(row, rgb)))
                        else:
                            while not sem.acquire(timeout=0.1):
                                if stop.is_set():
                                    return
                            b = new_bindings(rgb)
                            cim.wait_for_async_ready(timeout_ms=1000)
                            if heavy:
                                ts[row, SUBMIT] = mono()
                            cim.run_async([b], partial(done, row=row, frame=frame, b=b))
                except Exception as e:  # noqa: BLE001
                    errors.append(repr(e))
                    stop.set()

            threads = [threading.Thread(target=capture_loop, daemon=True),
                       threading.Thread(target=infer_loop, daemon=True)]
            for t in threads:
                t.start()
            while mono() < t_end and not stop.is_set():
                try:
                    row, frame, b = q_out.get(timeout=0.1)
                except queue.Empty:
                    continue
                post_sink(row, frame, b)
    except KeyboardInterrupt:
        errors.append("KeyboardInterrupt")
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=3)
        cam.stop()
        cam.close()
        if a.npu == "async":
            time.sleep(0.2)                                   # let in-flight callbacks finish
        if a.sink == "display":
            cv2.destroyAllWindows()

    temp_end = vc("measure_temp")
    throttled = vc("get_throttled")

    # --- save (after the run) ----------------------------------------------------------------------------
    n = counter[0]
    t_ = ts[:n]
    shown = t_[:, SINK] > 0
    meas = shown & (t_[:, SINK] >= t_meas)
    idx = np.nonzero(meas)[0]
    if not heavy:
        t_[:, [GOT, PRE, SUBMIT, INFER, POST]] = 0
    data = np.column_stack([idx, t_[idx], ndet[idx]])
    with open(a.out + ".csv", "w") as f:
        f.write(",".join(CSV_COLS) + "\n")
        for r, c in zip(data, topc[idx]):
            f.write(",".join(str(int(v)) for v in r) + f",{c:.4f}\n")

    captured_in_window = int(((t_[:, SENSOR] >= t_meas - int(0.5e9)) & ~shown).sum())
    meta = {
        "args": vars(a), "hef_path": os.path.relpath(a.hef, REPO),
        "camera": {"sensor_mode": [mw, mh], "main_size": list(main_size), "buffer_count": cfg["buffer_count"],
                   "frame_duration_limit_us": fd_min, "first_frame_metadata": first_md},
        "letterbox": vars(lb), "hailo_output": {"name": out_name, "shape": list(out_shape)},
        "temp_start": temp_start, "temp_end": temp_end, "throttled": throttled,
        "frames_captured_total": int(n), "frames_shown_total": int(shown.sum()),
        "frames_measured": int(len(idx)),
        "frames_not_shown_near_window": captured_in_window,
        "latest_slot_dropped": link.dropped if isinstance(link, LatestSlot) else None,
        "errors": errors, "t_start_ns": int(t_start), "t_meas_ns": int(t_meas), "t_end_ns": int(t_end),
    }
    with open(a.out + ".json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    if a.save_frame and last_frame[0] is not None:
        cv2.imwrite(a.save_frame, last_frame[0])

    if len(idx) > 1:
        sink = t_[idx, SINK]
        lat = (sink - t_[idx, SENSOR]) / 1e6
        fps = (len(idx) - 1) / ((sink[-1] - sink[0]) / 1e9)
        print(f"[pipeline] {len(idx)} frames, distinct sensor ts {len(np.unique(t_[idx, SENSOR]))}, "
              f"fps {fps:.2f}, latency mean {lat.mean():.1f} p99 {np.percentile(lat, 99):.1f} ms, "
              f"dets/frame {ndet[idx].mean():.2f}, {temp_start} -> {temp_end}, {throttled}"
              + (f", ERRORS {errors}" if errors else ""), flush=True)
    else:
        print(f"[pipeline] too few frames measured ({len(idx)}); errors: {errors}", flush=True)

    # Explicit HailoRT teardown in a fixed order: letting Python destroy these objects implicitly when
    # main() returns segfaults (exit 139) on HailoRT 4.23.
    if threads:
        q_out = None  # noqa: F841 (drop queued bindings)
    b = None  # noqa: F841
    cim.shutdown()
    cim.__exit__(None, None, None)
    vdev.release()


if __name__ == "__main__":
    main()
