# R-TOD replication on Raspberry Pi 5: running notes

Decision log and findings, kept as the work goes. The final write-up is built from this file.

Paper: W. Jang, H. Jeong, K. Kang, N. Dutt, J.-C. Kim, "R-TOD: Real-Time Object Detector with Minimized
End-to-End Delay for Autonomous Driving", IEEE RTSS 2020, pp. 191-204. DOI 10.1109/RTSS49844.2020.00027.
Open copy: https://arxiv.org/abs/2011.06372. Code: https://github.com/aveeslab/r-tod.

## 1. Goal (decided 2026-12-09)

Apply the paper's measurement method to our own setup and draw a graph like the paper's Fig. 1:
the same timestamps, real camera / Picamera2 settings as the variants, and a comparison of cycle time with
end-to-end latency. We are **not** trying to force the paper's numbers. If Picamera2 already keeps
latency close to the cycle time, that is a valid result.

An app-level FIFO queue (`--queue-depth`) that would emulate OpenCV/V4L2 buffering was proposed and
**rejected**: it would only rebuild the paper's setup instead of measuring ours.

## 2. What the paper did (verified against the arXiv PDF text)

| Item | Paper |
|---|---|
| Hardware | Nvidia Jetson AGX Xavier, 16 GB RAM, 8-core ARM CPU, 512-core integrated Volta GPU |
| Software | Ubuntu 18.04, JetPack 4.2.2, custom-compiled OpenCV 3.3.1 |
| Detector | Darknet (AlexeyAB fork), YOLO v2 / v3 / v4 pre-trained on MS COCO, `.cfg` + `.weights`, 608×608 input |
| Camera | Logitech C930e USB camera, USB 2.0 high-speed, UVC driver (V4L2), 640×480, 30 fps, YUYV 16 bpp |
| Capture | OpenCV `VideoCapture`, which keeps a frame queue; default queue size **Q = 4** |
| Display | OpenCV, bounding boxes drawn on the frame |
| On-demand capture | OpenCV patched with an environment variable `QLEN`; `QLEN=0` = capture only when needed |

**Fig. 1** (the first results graph): "Average end-to-end delays and cycle times (i.e., inverse of frame
rates) of Darknet YOLO (v2, v3, and v4) object detectors on three different hardware platforms."
Horizontal bars, time in ms, one pair (cycle time, delay) per model × platform:

| Platform | Model | Cycle time (ms) | End-to-end delay (ms) | Delay / cycle |
|---|---|---|---|---|
| Jetson TX2 | v2 | 215 | 1423 | 6.6 |
| Jetson TX2 | v3 | 405 | 2648 | 6.5 |
| Jetson TX2 | v4 | 422 | 2751 | 6.5 |
| Jetson AGX Xavier | v2 | 107 | 822 | 7.7 |
| Jetson AGX Xavier | v3 | 163 | 1070 | 6.6 |
| Jetson AGX Xavier | v4 | 175 | 1177 | 6.7 |
| RTX 2080 Ti | v2 | 33 | 114 | 3.5 |
| RTX 2080 Ti | v3 | 33 | 102 | 3.1 |
| RTX 2080 Ti | v4 | 33 | 102 | 3.1 |

Paper's reading: on Xavier with v3 "its cycle time is 163 ms ... the actual measured value is 1070 ms that is
around six times the cycle time". With on-demand capture, zero-slack and contention-free pipelines the v3
delay drops 1070 → 383 → 310 → 261 ms (−76 %).

Definitions in the paper:
- **End-to-end delay**: "from the physical appearance of an object ... until its first detection is
  reported". It includes the capture delay d_capt (the object appears between two captures). In the analysis
  sections d_capt is randomly generated to simulate the appearance; d_tran is measured.
- **Cycle time**: inverse of the frame rate of detection results.

## 3. Our setup and how it differs

| Item | Ours | Why |
|---|---|---|
| Hardware | Raspberry Pi 5 (16 GB), CPU only (4× Cortex-A76) | the platform under study |
| Camera | Arducam 5MP OV5647 on CSI, Picamera2 0.3.39 / libcamera 0.8.0 | the camera on this Pi |
| Detector | YOLO11n, **NCNN** format (see §4) | Darknet targets CUDA GPUs; the Pi has none |
| Capture | Picamera2 `capture_request()`; variants via `buffer_count`, `queue`, `flush` | real settings only (§1) |
| Display | OpenCV window (Qt5 via Xwayland, `DISPLAY=:0`) on the HDMI screen | same role as the paper's OpenCV display |

**Difference that matters most: capture buffering.** OpenCV `VideoCapture` over V4L2 hands the app the
**oldest** of Q = 4 queued frames, so with a slow detector each frame waits ≈ Q cycles. Picamera2 0.3.39
(checked in its source, `picamera2.py`) keeps **at most one** finished frame (`queue=True`, the default) or
none (`queue=False`), recycling older ones. The other `buffer_count` buffers are being filled by the driver
and are not queued for the app. So Picamera2 already behaves close to "latest frame"; we expect a much
smaller latency/cycle ratio than the paper's 6-7×.

**On-demand capture on Picamera2:** `capture_request(flush=True)` discards finished frames whose exposure
started (`SensorTimestamp − ExposureTime`) before `time.monotonic_ns()` at the request. Combined with
`queue=False` this is the closest match to the paper's `QLEN=0`. The Pi camera is free-running (no
hardware trigger), so a request may wait up to about one camera period for a fresh frame.

**Start point of latency:** the paper starts at the object's physical appearance (adds d_capt, up to one
camera cycle). We start at t1 = the sensor timestamp of the frame, so our latency excludes d_capt. To be
stated next to every comparison with the paper.

**Clarifications (2026-12-09 discussion):**

- *Does on-demand capture lose frames?* When the detector is slower than the camera, frames are dropped in
  **both** designs; only which ones differs. Buffered (OpenCV, Q = 4): new frames are dropped while the queue
  is full and the detector gets the **oldest** queued frame (≈ Q cycles old). On-demand: unrequested frames
  are dropped and the detector gets the **newest** one. Throughput (cycle time, results per second) is the
  same; only the age of the processed frame changes. That is why R-TOD's delay fell 1070 → 383 ms at an
  unchanged detection rate. The cost of skipped frames is the capture delay d_capt, present in both designs.
- *So what is the benefit, if the same number of frames is dropped?* The benefit is the **age of the
  picture when its result is shown**, not fewer drops. Example: camera every 33 ms, detector 100 ms, Q = 4.
  Buffered: the detector takes a frame that already waited ≈ 300 ms, so each result describes the scene
  ≈ 400 ms ago. On-demand: it takes a frame 0-33 ms old, so each result describes the scene ≈ 100-133 ms ago.
  Both give a result every 100 ms (same cycle time) and both skip about 2 of 3 frames; skipping is forced by
  the detector's capacity, and the only choice is to skip old frames (stay current) or new ones (work
  through a backlog). For a car at 50 km/h (≈ 14 m/s), the paper's 1070 → 383 → 261 ms means the car moves
  ≈ 15 m → 5 m → 3.6 m before a pedestrian is detected. Hence the graph compares e2e latency (how old the
  shown picture is) with cycle time (how often results appear): latency ≈ several cycles = backlog;
  latency ≈ one cycle + a little = no waiting.
- *Is Picamera2 with `buffer_count` > 1 the same as R-TOD's buffering?* No. OpenCV's Q slots hold finished
  frames waiting for the app (oldest first). Picamera2's `buffer_count` is the number of buffers the camera
  can write into; Picamera2 still keeps at most one finished frame for the app and recycles the rest.

| Picamera2 setting | Closest R-TOD equivalent |
|---|---|
| `queue=True` (default), any `buffer_count` | queue of 1 holding the latest frame (up to one camera period old) |
| `queue=False` | near on-demand: wait for the next frame to complete |
| `capture_request(flush=True)` + `queue=False` | on-demand, `QLEN=0`: a frame whose exposure started after the request |
| first-in, first-out queue of Q = 4 | not available in Picamera2 |

  Hypothesis to test with the `--buffer-count` variant: e2e latency barely changes between small and large
  `buffer_count`. If it grows, the reading of the source was incomplete.

- *What `buffer_count` does.* It is the number of frame-sized buffers that circulate: empty and queued to
  the camera → filled by sensor + ISP (one at a time) → finished and handed to Picamera2 → kept as the latest
  frame (max 1), given to the app until it releases it, or recycled → empty again. It decides
  (1) whether the hardware always has an empty buffer at each frame start (if not, that frame is lost),
  (2) whether Picamera2 can keep a finished frame ready (never with `buffer_count = 1`), and (3) memory
  (≈ 3.8 MB per buffer at 1296×972 RGB). Defaults: still 1, preview 4, video 6. It does **not** change the
  order or age of the frames the app receives. Expected effect in our runs: with 1-2 buffers, more frame
  drops and longer capture waits (t1 → t2), visible mainly when the detector is fast; no R-TOD-style queueing.
- *Design rule for `infer.py`:* copy the image out of the request and release it immediately
  (`capture_request()` → `make_array()` → `release()`), so the buffer is not held for the whole cycle. The
  copy time is part of t1 → t2.

## 4. Why NCNN (decided 2026-12-09)

The paper uses Darknet's native format because Darknet runs on the CUDA GPUs of its Jetson / RTX platforms.
The Pi 5 has no CUDA GPU, so we use the fastest CPU runtime for YOLO on the Pi.

- **Ultralytics, Raspberry Pi guide** (https://docs.ultralytics.com/guides/raspberry-pi/, section "Use NCNN on
  Raspberry Pi"): "Out of all the model export formats supported by Ultralytics, NCNN delivers the best
  inference performance on Raspberry Pi devices because it is highly optimized for mobile and embedded
  platforms such as ARM." Their Raspberry Pi 5 table (YOLO26n, FP32, 640, Ultralytics 8.4.108; the page has
  no multi-format YOLO11 table): PyTorch 299.09 ms, ONNX 125.99, OpenVINO 104.55, MNN 91.87, **NCNN 67.03 ms**,
  lowest of all 8 formats (also for YOLO26s: 172.88 ms). Inference time only, no pre/post-processing.
- **Our own measurements** (`lecture/bench/results/comparison.md`, YOLO11n, 640×640, Pi 5 16 GB, 4 threads,
  COCO128 in memory, 300 frames after 30 warm-up, inference median):
  PyTorch FP32 247.7 ms, ONNX Runtime FP32 148.7 ms, NCNN FP32 153.3 ms, **NCNN FP16 (default) 71.4 ms**,
  ONNX Runtime INT8 61.3 ms (but mAP 0, broken), ONNX INT8 with FP32 head 78.2 ms (mAP50-95 0.479 vs 0.502).
  NCNN FP16 is the fastest CPU option with unchanged accuracy (mAP50-95 0.4985 vs 0.5024). Note: NCNN's
  lead over ONNX Runtime comes from its default FP16 arithmetic; at FP32 the two are equal.

## 5. Timestamps we record (same points as the paper)

| | Point | Source |
|---|---|---|
| t1 | frame captured by the sensor | `SensorTimestamp` from the frame metadata (clock to be checked, §6) |
| t2 | frame received by the script | `time.monotonic_ns()` after `capture_request()` returns |
| t3 | preprocessing done (letterbox, colour, tensor) | `time.monotonic_ns()` |
| t4 | inference done | `time.monotonic_ns()` |
| t5 | postprocessing done (decode, NMS) | `time.monotonic_ns()` |
| t6 | result shown (after `imshow` + `waitKey(1)`) | `time.monotonic_ns()` |

Derived per frame: cycle_time_ms = t6 − previous t6; fps = 1000 / cycle_time_ms; e2e_latency_ms = t6 − t1;
per-stage times. t6 is when the frame is handed to the window system, not light leaving the screen.

## 6. Clock of SensorTimestamp (measured 2026-12-10)

Expectation: CLOCK_MONOTONIC. Evidence so far: Picamera2's own `flush` code compares `SensorTimestamp`
directly with `time.monotonic_ns()`. To confirm: capture ~20 frames, check that
`time.monotonic_ns()` at arrival − `SensorTimestamp` is small and positive. MONOTONIC and BOOTTIME differ only
by time spent suspended (≈0 on a Pi that never suspends), so the test cannot separate those two, and it does
not matter here.

**Result (measured 2026-12-10).** Camera: OV5647 (Pi Camera v1.3), CSI. Modes: 640×480 @ 62.5 fps,
1296×972 @ 46.3, 1920×1080 @ 32.8, 2592×1944 @ 15.6. Test: 640×480 RGB888 video config, 25 frames,
request released immediately, auto exposure (ExposureTime 33.2 ms, FrameDuration 33.3 ms = 30 fps).

| Clock at arrival − SensorTimestamp | min | median | max |
|---|---|---|---|
| CLOCK_MONOTONIC | 15.53 ms | 15.75 ms | 18.62 ms |
| CLOCK_BOOTTIME | 15.53 ms | 15.75 ms | 18.63 ms |
| CLOCK_REALTIME | ≈ 1.8 × 10⁹ s | | |

- SensorTimestamp is on CLOCK_MONOTONIC (equal to BOOTTIME here): small, positive, steady gap. Confirmed.
- Metadata also carries `FrameWallClock` (ns since 1970), i.e. the same instant on the wall clock
  (time_ns − FrameWallClock = 18.6 ms on the first frame, same as the MONOTONIC gap). Not used for durations.
- **Correction to the expectation below:** the gap (≈ 16 ms) is shorter than the exposure (33 ms), so on
  this camera SensorTimestamp cannot be the start of exposure. It matches the start of frame readout
  (CSI frame-start), i.e. roughly the end of exposure of the first row. So e2e = t6 − t1 excludes the
  exposure time as well as the paper's d_capt; ≈ 16 ms is readout + ISP + delivery to Python.
  Log `ExposureTime` per frame so it can be added if wanted.

**Lifetime of one frame (discussed 2026-12-10).** The OV5647 has a rolling shutter: rows are exposed and read
one after another, each row shifted by one line time.

| Step | What happens | Duration here | Marker |
|---|---|---|---|
| 0 | object appears, waits for the next exposure (paper's d_capt) | 0 … 1 frame period | not measurable |
| 1 | exposure: row collects light for `ExposureTime` | 33.2 ms (auto exposure) | — |
| 2 | readout starts (first row), CSI-2 frame-start | — | **t1 = SensorTimestamp** |
| 3 | readout of all rows over CSI-2 into RAM (raw Bayer) | < 16 ms (mode max 62.5 fps) | frame end |
| 4 | ISP (PiSP): demosaic, colour, scale → RGB888 | a few ms | — |
| 5 | libcamera completes request → Picamera2 → `capture_request()` returns | ≤ 1 ms if fresh; more if the frame waited | **t2** |

Measured t2 − t1 ≈ 15.7 ms = steps 3 + 4 + 5 (split between them not measured). Frame period
(`FrameDuration`) = 33.3 ms; exposure of the next frame overlaps readout of the current one.

**What t1 is: sources (checked 2026-12-10).**
- Picamera2 manual (RP-008156-DS-7), metadata table: *"SensorTimestamp — The time this frame was produced by
  the sensor, measured in nanoseconds since the system booted. The time is sampled on the camera start of
  frame interrupt, which occurs as the first pixel of the new frame is written out by the sensor."* And in
  the flush section: *"...that the first pixel was read out of the sensor. So we have to further subtract the
  image exposure time to find out when the first pixel started being exposed."*
  https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf
- Kernel driver `rp1_cfe/cfe.c`, `cfe_sof_isr_handler()`: `node->ts = ktime_get_ns();` then
  `vb.vb2_buf.timestamp = node->ts;`, i.e. taken in the frame-start interrupt with the kernel monotonic
  clock. https://github.com/raspberrypi/linux/blob/rpi-6.12.y/drivers/media/platform/raspberrypi/rp1_cfe/cfe.c
- libcamera RPi pipeline `pisp.cpp`, `cfeBufferDequeue()`: `ctrl.set(controls::SensorTimestamp,
  buffer->metadata().timestamp)`, passed on unchanged (and `FrameWallClock` derived from it).
  https://github.com/raspberrypi/libcamera/blob/main/src/libcamera/pipeline/rpi/pisp/pisp.cpp
- Conflicting generic text: libcamera `control_ids_core.yaml` defines SensorTimestamp as *"the time when the
  first row ... is exposed"* on *CLOCK_BOOTTIME*. That is the API-wide definition; the Pi implementation
  above does not follow it (start of readout, MONOTONIC). Our measurement (t2 − t1 ≈ 16 ms < 33 ms exposure,
  equal against MONOTONIC and BOOTTIME) matches the Pi implementation.
- Start of exposure of the first row, if ever needed: t1 − ExposureTime (the manual's own recipe).

**Why a sensor spends part of each frame period "held in reset" (discussed 2026-12-10).**
Each row repeats: reset (charge thrown away) → exposure → readout, once per frame period. When the exposure
is shorter than the frame period, the leftover time is reset; exposure starts just late enough to end at the
row's fixed readout slot. A short exposure does not make the frame arrive earlier. Across the whole sensor,
a frame period = readout of all rows (< 16 ms in the 640×480 mode) + vertical blanking (nothing sent);
fps is set by stretching the blanking. Because of the rolling shutter, the next frame's exposure overlaps the
current readout, so frame period ≈ max(readout limit, exposure), not exposure + readout.

Reset is leftover time in *bright* light, not something useful in the dark: in the dark auto exposure makes
the exposure as long as the frame period (our test: 33.2 of 33.3 ms, almost no reset). Why not make the frame
period always equal to the exposure?
1. Readout sets a floor (~16 ms here, 62.5 fps max): a 1 ms exposure cannot give 1000 fps.
2. The lens aperture is fixed and analogue gain is already ≥ 1, so in bright light shortening exposure is the
   only way to avoid over-exposure; the frame period cannot simply follow it upward either.
3. A steady fps is wanted: otherwise cycle time would change with the lighting.

Consequences for the experiment:
- The picture shows light from [t1 − ExposureTime, t1]; long exposure = older on average + motion blur.
- In very dark scenes auto exposure may lengthen FrameDuration (lower fps), changing cycle time without the
  detector being involved. Log `ExposureTime` and `FrameDuration` per frame; run all variants in the same,
  well-lit scene.
- A shorter frame period does help latency (less wait before the next exposure, fresher frame): the
  `--fps` variant (640×480 @ 60 vs 30 fps, good light) tests this.

How the "sensor clock vs Pi clock" worry is resolved (discussed 2026-12-10):
- There is only one clock involved. The sensor does not report its own time. The Pi's kernel stamps each
  frame (V4L2 buffer timestamp) as it arrives over CSI-2, and libcamera passes that on as `SensorTimestamp`.
  So t1 is already in a Pi system clock; the only question is *which* one.
- Candidates: CLOCK_MONOTONIC (`time.monotonic_ns()`), CLOCK_BOOTTIME (same plus suspend time), and
  CLOCK_REALTIME (`time.time_ns()`, wall clock since 1970, can jump with NTP). Measured on this Pi
  2026-12-10: BOOTTIME − MONOTONIC = 0.001 ms; REALTIME − MONOTONIC ≈ 1.8 × 10⁹ s. So mixing in wall-clock
  time would give nonsense, while MONOTONIC vs BOOTTIME makes no difference on this machine.
- Rule in `infer.py`: t2–t6 all use `time.monotonic_ns()`; t1 is `SensorTimestamp` as is, no offset added.
  Wall-clock time is used only for the ISO `timestamp` column (labelling, never for durations).
- Check at start-up: the first frames' `t2 − t1` must be positive and roughly one frame time plus ISP time
  (expected tens of ms). If it is negative or huge, the clock assumption is wrong and the script warns.
  The CSV also keeps the raw `t1_ns`, so any later correction can be applied offline.
- What t1 means: expected to be start of exposure, but the measurement above shows it is the start of
  readout on this camera. So e2e = t6 − t1 excludes exposure and the paper's d_capt (object appears →
  next exposure starts; they simulate it randomly). We report e2e without them and say so next to the graph.

## 7. Variants planned

Main grid (updated 2026-12-10): 3 capture modes × 2 pipeline structures = 6 runs.

| Capture mode → / structure ↓ | `queue=True` (default) | `queue=False` (`--no-queue`) | on-demand (`--on-demand`) |
|---|---|---|---|
| serial (default) | `run.sh` | `run.sh --no-queue` | `run.sh --on-demand` |
| parallel fetch (Darknet) | `run.sh --parallel-fetch` | `run.sh --parallel-fetch --no-queue` | `run.sh --parallel-fetch --on-demand` |

Capture modes: `queue=True` = newest held frame, no wait; `queue=False` = wait for the next frame to finish
(its exposure may have begun before the request); on-demand = `queue=False` + `capture_request(flush=True)`,
a frame whose exposure started after the request (paper's `QLEN=0`).

Secondary variants (on the most informative cells of the grid):

| Variant | Setting |
|---|---|
| Buffer size | `--buffer-count 2` vs a larger value |
| Detector vs camera speed | camera `--fps` (30 vs 60), `--extra-delay-ms` (NCNN only, see §4) |
| Later: fetch offset (paper's zero-slack) | delay the parallel fetch so the frame arrives just as the detector is free (§13) |
| Later: more pipeline stages | §13 |

## 8. Graph planned

**Decision (2026-12-10):** match the scope of each paper figure. The paper's Fig. 1 only introduces the
problem (3 platforms × YOLO v2/v3/v4, before any fix). We have one platform and one model, so our Fig. 1 is
Pi 5 + YOLO11n with the two "problem" settings: serial and parallel fetch, both `queue=True`. The
`queue=False` and on-demand settings belong to the solution part of the paper and get their own graph when
we reach it. Accelerator platforms (e.g. Hailo) may be added later as more "platforms".
Made: `figures/fig1_cycle_vs_e2e_2026-12-10.png` by `plot_fig1.py` (serial 93 / 127 ms,
parallel 94 / 219 ms, hand-test data). Plain means; no SD bars, as in the paper. Figures live in this project's own
`figures/` folder (user decision 2026-12-10: no common repo-level figures folder).

Original plan (kept for reference):

Like the paper's Fig. 1: horizontal bars, cycle time next to e2e latency (mean, with SD or p99), one pair per
variant, with the paper's Xavier v3 pair (163 / 1070 ms) as a reference. Plus a stacked bar of the stages
(t1→t2 capture/transfer, t2→t3 preprocessing, t3→t4 inference, t4→t5 postprocessing, t5→t6 display).

## 9. Environment facts (Phase 0, 2026-12-09)

- Picamera2 0.3.39 (apt), libcamera 0.8.0, rpicam-apps 1.15.0
- Python env: `venv_vision` at the repo root (Ultralytics 8.4.54, ncnn 1.0.20260114, OpenCV 4.13 with Qt5,
  apt Picamera2 via `--system-site-packages`)
- Desktop: labwc with Xwayland on `:0`
- CPU governor at the time: `ondemand` (`setup.py` will suggest `performance` for measured runs)
- Camera: not connected yet

## 10. Open items

- [x] Connect the camera; list its modes (2026-12-10, OV5647)
- [x] Clock check (§6)
- [x] Build `infer.py`, `run.sh`, README; test runs (default and on-demand), 2026-12-10, see §11
- [x] Main grid of 6 settings hand-tested (§12); Fig. 1-style graph made (§8), 2026-12-10
- [ ] Repeat the runs with the performance-analysis tool (measured sessions), in good light
      (exposure was 33 ms = whole frame period in the hand tests)
- [ ] Solution-part graph (queue=False, on-demand) when the paper reading reaches that section
- [ ] Later: `--fetch-offset-ms` (zero-slack), multi-stage pipeline / multiprocessing (§13)
- [ ] Final document from this file

## 11. First hand tests (2026-12-10)

640×480 @ 30 fps, NCNN FP16, 4 threads, display on, indoor (ExposureTime 33.2 ms), ~15 s each, stopped with
SIGINT; means over frames 5+. Both CSVs written correctly (ISO timestamp, all columns filled).

| Variant | cycle | e2e | wait (t2−t0) | t2−t1 | pre | infer | post | display | sensor frames skipped |
|---|---|---|---|---|---|---|---|---|---|
| default | 91.8 ms | 122.1 ms | 0.2 | 30.5 | 5.1 | 82.5 | 0.7 | 3.4 | 2.0 |
| on-demand | 155.8 ms | 107.9 ms | 63.3 | 15.3 | 4.2 | 84.2 | 0.7 | 3.4 | 4.1 |

Reading:
- Default: e2e/cycle = 1.33. The frame is ~30 ms old when received (15 ms readout/ISP + on average half a
  frame waiting as "latest"); no FIFO build-up. Far from the paper's 163 vs 1070 ms.
- On-demand: the frame is as fresh as possible (15 ms), but waiting for a new exposure costs 63 ms, so the
  cycle time rises 64 ms and e2e falls only 14 ms. With Picamera2 there is no queue for on-demand to remove,
  so here it costs throughput and buys little freshness; e2e < cycle because the wait happens before t1.
- NCNN FP16 inference in the live loop: ~83 ms (vs 71 ms in the bench; camera/ISP/display share the CPU).
- Infrastructure note: OpenCV's Qt prints harmless "QFontDatabase: Cannot find font directory" warnings.

## 12. Did on-demand raise the cycle time in the paper? No → added `--parallel-fetch` (2026-12-10)

Paper, §VI-C: *"on-demand capture and a zero-slack pipeline do not increase the object detection cycle time,
whereas a contention-free pipeline slightly increases the object detection cycle time. However, note that the
increases are rather marginal."* Fig. 13(b): *"queue sizes do not affect the object detection cycle time."*

Reason for the difference: the Darknet demo runs fetch, detect and display in parallel threads each cycle,
so the fetch thread's wait for a fresh frame (b_fetch) is hidden behind inference. Our first `infer.py` was
serial, so the 63 ms wait added straight onto the cycle (§11). Decision (user, 2026-12-10): add the
Darknet structure as an option, `--parallel-fetch`: frame k+1 is fetched in a background thread while frame
k is processed. Serial stays the default so both can be compared. New columns: `tk_taken_ns` (loop takes
the frame), `held_before_processing_ms` (t2 → tk), `loop_blocked_ms` (time the loop waited for a frame);
`preprocess_ms` is now tk → t3.

GIL finding: ncnn's Python `extract()` holds the GIL for the whole inference (a spinning Python thread got
~5 % of its normal progress during an 89 ms extract). Picamera2's request handling is Python too, so with
`--parallel-fetch` a frame that is ready during inference is only delivered once inference ends (t2 − t1
rises from 15 to ~40 ms in on-demand). Waiting is still overlapped, so the cycle time is unaffected.

Hand tests, same conditions as §11 (dim room, exposure 33 ms), ~15 s each, frames 5+:

| Variant | cycle | e2e | e2e/cycle | wait (t0→t2) | t2−t1 | held | loop blocked | infer |
|---|---|---|---|---|---|---|---|---|
| serial, default (`queue=True`) | 93.3 | 126.7 | 1.36 | 0.2 | 33.6 | 0.5 | 0.7 | 84.0 |
| serial, `queue=False` | 102.0 | 106.0 | 1.04 | 11.4 | 15.5 | 0.5 | 11.9 | 82.0 |
| serial, on-demand | 154.7 | 106.6 | 0.69 | 63.4 | 15.3 | 0.5 | 63.9 | 83.0 |
| parallel, default (`queue=True`) | 93.7 | 219.3 | 2.34 | 2.0 | 35.3 | 90.4 | 0.0 | 84.4 |
| parallel, `queue=False` | 92.8 | 184.1 | 1.98 | 86.0 | 86.0 | 5.4 | 0.0 | 83.5 |
| parallel, on-demand | 93.0 | 136.6 | 1.47 | 88.3 | 39.8 | 4.1 | 0.3 | 83.6 |

(`queue=False` rows added 2026-12-10, 15:27, same conditions.)

Reading:
- Serial `queue=False` gives the best balance here: it waits only for the frame currently being read out
  (≈ 11 ms), so e2e ≈ cycle (1.04): almost as fresh as on-demand, at a small cycle-time cost.
- Parallel `queue=False`: the next frame finishes ≈ 0–33 ms after the request, but the GIL keeps Picamera2 from
  delivering it until inference ends, so it is ≈ 86 ms old on receipt; e2e lies between default and on-demand.
- With the paper's (Darknet) structure, prefetching makes each frame wait ~1 cycle before processing, so
  e2e ≈ 2.3 × cycle: the same kind of gap as the paper, from the pipeline structure, without any V4L2 queue.
- On-demand in that structure cuts e2e 219 → 137 ms (−38 %) with no cycle-time cost: the paper's result.
- In the serial structure there is nothing for on-demand to remove; it only trades cycle time for freshness.

## 13. Discussion: parallel + on-demand latency, and more pipeline threads (2026-12-10)

**Why is e2e higher with parallel + on-demand (137 ms) than serial + on-demand (107 ms)?**
In the parallel structure the request for frame k+1 is issued when the loop starts on frame k. The fresh
frame is ready ≈ 63 ms later (rest of the current frame + exposure + readout), but the loop is busy for
≈ 93 ms, so the frame waits ≈ 30 ms before it is used. In serial mode the request is issued only when the
loop is free, so nothing waits. Breakdown: serial 15 (t2−t1) + 0.5 (held) + 91 (processing) ≈ 107;
parallel 40 + 4 + 93 ≈ 137. With ncnn holding the GIL that 30 ms shows up in t2−t1 (Picamera2 cannot hand
the frame over during inference); without the GIL it would show up as `held_before_processing_ms`. The
total is the same either way: the wait is structural. This is the paper's "fetch-thread slack"; their
zero-slack pipeline removes it by delaying the fetch (offset θ_fetch) so the frame arrives just as the
detector becomes free. Candidate option: `--fetch-offset-ms`.

**More threads, one per stage (fetch, preprocess, inference, postprocess, display)?** Yes, a valid further
experiment (distribution of work over threads/cores, as in the paper's §IV and its contention-free
pipeline). Expectations to test:
- Pipelining raises throughput (cycle ≈ slowest stage) but each extra stage boundary adds waiting, so e2e
  tends to rise: the same throughput/latency trade-off the paper studies.
- Inference is ≈ 84 of ≈ 93 ms. Moving pre/post/display (≈ 9 ms) to other threads can cut the cycle by at most
  ≈ 9 ms (Amdahl). Bigger gains need the inference itself split or a faster detector.
- GIL: ncnn's Python binding holds it during inference, so Python *threads* cannot really run other stages
  meanwhile (cv2/numpy release it, but the hand-offs and Picamera2 are Python). Real overlap needs
  `multiprocessing` (one process per stage, frames in shared memory) or a runtime that releases the GIL.
- Cores: 4 cores, ncnn uses 4 threads. Extra stage workers compete with inference; the split of cores
  (e.g. ncnn 3 threads + 1 core for the rest, `taskset`) is part of the experiment. Memory contention is
  the paper's third effect (contention-free pipeline).

## Daily log

### 2026-12-10
- Camera connected: OV5647, modes 640×480 @ 62.5 … 2592×1944 @ 15.6 fps (§6).
- Clock check: `SensorTimestamp` is CLOCK_MONOTONIC (arrival − SensorTimestamp ≈ 15.7 ms, steady); confirmed in
  the Picamera2 manual, the RP1 CFE driver and the libcamera RPi pipeline. It marks the start of readout
  (frame-start interrupt), not start of exposure; libcamera's generic definition says otherwise (§6).
- Explained the lifetime of a frame (exposure → readout → ISP → Picamera2 → script) and why part of each frame
  period is spent in reset; frame period vs exposure and their effect on latency (§6).
- Built `infer.py`, `run.sh`, README; all t1–t6 plus wait/held/blocked times, exposure and frame duration per
  frame; A4-compliant CSV (§5, §11).
- Paper check: on-demand does not raise the cycle time in R-TOD because Darknet fetches in a parallel thread.
  Added `--parallel-fetch` (Darknet structure). Found ncnn holds the Python GIL during inference (§12).
- Hand-tested 3 capture settings × 2 structures (§12). Key result: the paper-like gap appears with the
  parallel-fetch structure (e2e 219 vs cycle 94 ms), not from Picamera2 buffering (serial: 127 vs 93 ms).
- Graph scope decision: each graph follows the paper section being reproduced; Fig. 1 = problem only (§8).
  Figure stored in this folder's `figures/`; `plot_fig1.py` regenerates it.
- Committed and pushed to `main` (fd921d8, 1805a4c).
