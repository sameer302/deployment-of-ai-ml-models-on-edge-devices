# R-TOD Fig. 1 on a Raspberry Pi 5: cycle time vs end-to-end latency

Reproduces the *measurement* behind Fig. 1 of R-TOD (Jang et al., "R-TOD: Real-Time Object Detector with
Minimized End-to-End Delay for Autonomous Driving", IEEE RTSS 2020, [doi:10.1109/RTSS49844.2020.00027](https://doi.org/10.1109/RTSS49844.2020.00027))
on our own setup: Pi 5 + CSI camera + YOLO11n on NCNN. The question is whether the end-to-end latency of a
live detector is much larger than its cycle time (the paper's finding on Jetson with OpenCV/V4L2 buffering),
or whether Picamera2 keeps them close. "No gap" is an acceptable result. Background, decisions and sources:
[`NOTES.md`](NOTES.md).

## Hardware and software

| Component | Used here | Set-up / reference docs |
|---|---|---|
| Raspberry Pi 5 | 16 GB, Raspberry Pi OS (Debian 13 Trixie), desktop on HDMI | [Raspberry Pi 5 getting started](https://www.raspberrypi.com/documentation/computers/getting-started.html) |
| Camera | OV5647 (Camera Module v1.3) on CSI port 0 | [Camera hardware](https://www.raspberrypi.com/documentation/accessories/camera.html), [camera software / rpicam-apps](https://www.raspberrypi.com/documentation/computers/camera_software.html) |
| Camera library | Picamera2 0.3.39 (apt, via `--system-site-packages`) | [Picamera2 manual (PDF)](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf), [GitHub](https://github.com/raspberrypi/picamera2) |
| Detector | YOLO11n, NCNN export, `aiml_models/.../cpu/yolo11n_ncnn_model/` | [Ultralytics on Raspberry Pi](https://docs.ultralytics.com/guides/raspberry-pi/), [Ultralytics NCNN export](https://docs.ultralytics.com/integrations/ncnn/), [ncnn](https://github.com/Tencent/ncnn) |
| Python env | shared `venv_vision` at the repo root | `requirements_vision.txt` |

Check the camera before running: `rpicam-hello --list-cameras` must list camera 0.

## Files

| File | What it does |
|---|---|
| `infer.py` | camera → preprocessing → YOLO11n (NCNN) → postprocessing → boxes → OpenCV window; logs t1–t6 per displayed frame and writes one CSV when stopped |
| `run.sh` | `cd` here, set `DISPLAY=:0` (+ `XDG_RUNTIME_DIR`, `QT_QPA_PLATFORM=xcb`), activate `venv_vision`, `exec infer.py "$@"`; optional `CORES=1-3` pins with `taskset` |
| `NOTES.md` | running log of the discussion, measurements and decisions (basis for the final report) |
| `logs/` | one CSV per run, `rtod_<variant>_run<PROFILER_RUN or manual>_<start time>.csv`, never overwritten |
| `plot_fig1.py` | Fig. 1-style graph (mean cycle time vs e2e latency per setting) from the newest CSV of each variant in `logs/`; `--variants` picks the settings |
| `figures/` | graphs of this project, e.g. [`fig1_cycle_vs_e2e_2026-12-10.png`](figures/fig1_cycle_vs_e2e_2026-12-10.png) (serial and parallel fetch, `queue=True`) |

## Timestamps (same points as the paper)

All on `CLOCK_MONOTONIC` (checked, see NOTES.md §6).

| | Point | Source |
|---|---|---|
| t1 | frame captured | `SensorTimestamp` metadata = start of sensor readout (frame-start interrupt) |
| t2 | frame received by the script | after `capture_request()` returns (`t0` = when the request was issued) |
| t3 | preprocessing done | letterbox 640×640, BGR→RGB, /255 |
| t4 | inference done | NCNN extract (+ `--extra-delay-ms`) |
| t5 | postprocessing done | decode + class-aware NMS |
| t6 | result shown | after `imshow` + `waitKey(1)`; = t5 with `--no-display` |

CSV columns: `timestamp` (ISO, for merging with the profiler), raw `t0…t6` in ns, `cycle_time_ms` (t6 −
previous t6), `fps`, `e2e_latency_ms` (t6 − t1), `wait_ms` (t2 − t0), `frame_age_at_receive_ms` (t2 − t1),
per-stage times, `sensor_frames_skipped`, `exposure_us`, `frame_duration_us`, `analogue_gain`, `detections`.

Not included in e2e (by definition, as noted next to every graph): the exposure itself (t1 − `ExposureTime`
is the start of exposure) and the paper's d_capt (object appears → next exposure starts).

## Running the variants

Stop each run with Ctrl+C (or `q` in the window). The first 5 frames are warm-up; the end-of-run summary skips them.

```bash
cd bottleneck_analysis/rtod_jang_rtss2020
bash run.sh                          # default: Picamera2 video config, buffer_count 6, queue=True, 640x480 @ 30 fps
bash run.sh --on-demand              # R-TOD on-demand: queue=False + capture_request(flush=True)
bash run.sh --parallel-fetch         # Darknet structure: fetch frame k+1 in a thread while frame k is processed
bash run.sh --parallel-fetch --on-demand
bash run.sh --no-queue               # queue=False only (no frame older than the request, no waiting for a new exposure)
bash run.sh --buffer-count 2         # fewer buffers in circulation (try 2 and e.g. 10)
bash run.sh --fps 60                 # faster camera (640x480 allows up to 62.5 fps)
bash run.sh --extra-delay-ms 200     # slower detector (adds a sleep to the inference stage)
bash run.sh --fp32                   # NCNN FP32 (≈2x slower than the default FP16)
bash run.sh --no-display             # no window; t6 = t5
bash run.sh --resolution 1296x972    # other camera mode (see rpicam-hello --list-cameras)
```

Other options: `--model DIR`, `--threads N` (default 4), `--conf`, `--iou`, `--fullscreen`, `--tag NAME`,
`--out-dir DIR` (default `logs/`).

Run all variants in the same, well-lit scene: in the dark, auto exposure lengthens the exposure (and may
lower the frame rate), which changes the numbers without the pipeline changing (NOTES.md §6).

With the profiler: give `run.sh` to `performance-analysis/raspberry_pi_5/setup.py` as the workload (it meets
GUIDE.md A4: ISO `timestamp` column, SIGINT/SIGTERM handled, one CSV per run with `PROFILER_RUN` in the name).

## What to expect

- **Default (`queue=True`)**: Picamera2 always hands out the newest finished frame and drops older ones, so
  there is no FIFO like OpenCV's V4L2 queue of 4. Expect e2e ≈ cycle time + frame age (≈ 0.5–1 frame period),
  i.e. e2e only slightly above the cycle time, not the several-fold gap of the paper.
- **`--on-demand`**: the frame is fresher (exposure starts after the request), but the script waits for it
  (exposure + readout), so cycle time goes up and e2e goes down a little. In the paper on-demand cut e2e a
  lot because it removed a 4-frame queue; here there is no such queue to remove.
- **`--buffer-count`**: affects frame drops and waiting, not frame age (the queue only ever holds the latest
  frame).
- **`--extra-delay-ms` / `--fps`**: a slower detector raises both cycle time and e2e by about the same amount;
  a faster camera shortens frame age.

- **`--parallel-fetch`** (the paper's Darknet structure): the next frame is fetched while the current one is
  processed. Each frame then waits about one cycle before processing, so e2e ≈ 2 × cycle. On-demand removes
  most of that wait without raising the cycle time, which is the paper's result. Without it (serial),
  on-demand's wait for a new exposure adds directly to the cycle time.

Columns specific to the structure: `held_before_processing_ms` (frame received → loop takes it),
`loop_blocked_ms` (loop waiting for a frame), `wait_ms` (request → frame received).

### Hand tests (2026-12-10, 640×480 @ 30 fps, NCNN FP16, 4 threads, dim room, exposure 33 ms, ~15 s each)

| Variant | Mean cycle time | Mean e2e latency | e2e / cycle |
|---|---|---|---|
| serial, default | 93.3 ms (10.7 fps) | 126.7 ms | 1.36 |
| serial, `--no-queue` | 102.0 ms (9.8 fps) | 106.0 ms | 1.04 |
| serial, `--on-demand` | 154.7 ms (6.5 fps) | 106.6 ms | 0.69 |
| `--parallel-fetch` | 93.7 ms (10.7 fps) | 219.3 ms | 2.34 |
| `--parallel-fetch --no-queue` | 92.8 ms (10.8 fps) | 184.1 ms | 1.98 |
| `--parallel-fetch --on-demand` | 93.0 ms (10.8 fps) | 136.6 ms | 1.47 |

These are unprofiled test runs (frames 5+), not results; measured sessions use the profiler. Details: NOTES.md §11–12.
