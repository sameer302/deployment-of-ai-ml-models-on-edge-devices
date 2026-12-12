# Pi 5 Pipeline Experiments for the Poster: Protocol for Claude Code

**Owner:** Sameer Kishor Nilkhan (Koita Centre for Digital Health, IIT Bombay)
**Written:** 11 Dec 2026
**Purpose:** produce fresh, defensible data for three poster figures about end-to-end pipeline optimization on a Raspberry Pi 5 + Hailo-8. Work step by step: each phase ends in a gate, and the gate's result decides the next step.

---

## 0. Read this first (instructions to Claude Code)

1. Read this whole file before doing anything. Then create the folder layout in §3 and start `LOG.md`.
2. Work phase by phase. At each **GATE**, write the numbers and your decision into `LOG.md` before moving on.
3. **You must not be running during official measurements** (see §2.1). You write and smoke-test the scripts. The user runs the official batches in a clean terminal, then restarts you to analyse the results. Every place where this happens is marked **HANDOFF**.
4. Never change the model. Use the same YOLOv11n HEF, batch size 1, for every live-pipeline run. Only the pipeline around the model may change.
5. Library APIs (Picamera2, HailoRT) differ between versions. Before writing code, check the installed versions and read the matching examples on the device: `pip show picamera2 hailort`, `hailortcli --version`, and Hailo's `Hailo-Application-Code-Examples` / `hailo-rpi5-examples` if present. Do not copy API calls from memory without checking them.
6. Ask the user only when: hardware is missing or misbehaving, a gate result is ambiguous, or you want to deviate from this plan. Otherwise decide by the rules here and log why.
7. Never delete raw data. Never report a number that isn't in the data files.

### The three figures this work must produce

| Fig | Shows | Poster placeholders it fills |
|---|---|---|
| **1. The gap** | Same model and chip: vendor benchmark FPS vs. NPU-only FPS on our Pi 5 vs. live camera pipeline FPS (baseline and optimized) | "vendor benchmark XX FPS, NPU alone XX FPS, live pipeline XX FPS" |
| **2. Where the time goes** | Time per frame (ms) for each pipeline stage in the baseline (and in the best variant) | "The slowest stage, XX, sets the pace" |
| **3. Before vs. after** | FPS and end-to-end latency (mean, p99) as each change is added | "XX → XX FPS, XX → XX ms" |

### Fallback ladder (what Fig 3 becomes if results are weak)

| Level | Fig 3 content | When |
|---|---|---|
| **A (target)** | Staircase: baseline → +O1 → +O2 → +O3 → +O4 on the live pipeline | Two or more changes are significant (§2.4) |
| **B** | Baseline vs. only the changes that were significant | Exactly one change beyond O2, or partial success |
| **C** | Baseline vs. multithreaded live pipeline (O2 only) | Only O2 is significant |
| **D (guaranteed)** | CPU-only thread-count sweep (Phase 1C): FPS and latency vs. number of threads | Nothing on the live pipeline is significant |

Phase 1C runs early so that Level D exists no matter what.

---

## 1. Hardware, software and scene

- Raspberry Pi 5 (16 GB), active cooler fitted
- Hailo-8 NPU on the M.2 HAT, PCIe Gen3 ×1
- Arducam OV5647 camera on CSI-2, Picamera2 / libcamera
- Model: YOLOv11n compiled HEF for Hailo-8 (from the Hailo Model Zoo). Record its exact file name, source and checksum (`sha256sum`)
- Output sink: draw boxes and show on a local HDMI monitor (`sink=display`). If no monitor is attached, draw boxes and discard the frame (`sink=headless`). Pick one, record it, and use it for every run in a comparison. Display vs. headless is a real variable, not noise; never mix them within one figure.

**Fixed test scene:** point the camera at a static scene containing a few COCO objects (e.g. a printed photo with people, a cup, a bottle) under constant indoor lighting. The scene must not change between runs. Mark the camera and scene positions with tape.

**Lock the camera exposure.** Auto-exposure lengthens the frame duration in dim light and silently lowers the camera's FPS. For every run, set auto-exposure off, a fixed `ExposureTime` and `AnalogueGain` that give a usable image, and `FrameDurationLimits` fixed to the mode's minimum frame duration (shortest frame time). The exposure time must be shorter than the frame duration. Record these values.

---

## 2. Measurement rules (from the project's edge-device guidelines)

### 2.1 Clean environment
- During official runs, nothing else runs on the Pi: no Claude Code, no browser, no other terminals doing work. Desktop compositor only if `sink=display` needs it.
- That is why official runs are a **HANDOFF**: you generate a single script, `run_batch.sh <phase>`. The user exits Claude Code, runs the script in a fresh terminal, then restarts Claude Code, which reads the results.
- Smoke tests (short runs to check that code works) are fine with you running. Never use smoke-test numbers in figures.

### 2.2 Fixed setup (record in `env/environment.md`)
- CPU governor `performance` on all cores (`cpufreq-set` or write to `scaling_governor`)
- PCIe Gen3 enabled (`dtparam=pciex1_gen=3` in `/boot/firmware/config.txt`); confirm the link with `sudo lspci -vv | grep -i lnksta`
- Record: OS and kernel (`uname -a`, `/etc/os-release`), firmware (`vcgencmd version`), HailoRT and firmware version (`hailortcli fw-control identify`), Picamera2/libcamera versions, Python version, `pip freeze`, the camera mode list (`rpicam-hello --list-cameras`), HEF details (`hailortcli parse-hef <hef>`), cooling, and ambient temperature (ask the user)

### 2.3 Each run
- Before each run, wait until the SoC temperature (`vcgencmd measure_temp`) is within 2 °C of the first run's starting temperature, or below 50 °C.
- 10 s warm-up (discarded), then 60 s measured.
- At least 3 repeats per configuration. If the standard deviation of FPS is above 5% of the mean, do 5.
- After each run, record `vcgencmd get_throttled`. Discard any run where throttling is non-zero, and log it.
- Timestamps: `time.monotonic_ns()`, written into a preallocated NumPy array inside the loop, saved to disk only after the run ends. Never write to disk or print inside the loop.
- Two instrumentation levels:
  - **Light pass:** per frame, only the sensor timestamp and the sink-done timestamp. Use light-pass numbers for FPS and latency in Fig 1 and Fig 3.
  - **Heavy pass:** timestamps after every stage. Use heavy-pass numbers for Fig 2 only.
  - Run both for the baseline and the final variant, and report the difference in mean latency (the profiler's own overhead).

### 2.4 Metrics and "significant"
- **Latency (end-to-end):** `t_sink_done − SensorTimestamp`. Picamera2's `SensorTimestamp` metadata is the frame start time in the same monotonic clock as Python. Verify on this device: it should always be earlier than the time you received the frame. Note in the log that this includes exposure and readout time.
- **FPS (delivered):** results completed at the sink per second = `(N − 1) / (t_sink_last − t_sink_first)`.
- **Camera FPS:** from the spacing between consecutive `SensorTimestamp`s.
- **Duplicate check:** count distinct `SensorTimestamp`s processed. A pipeline must never report more FPS than distinct camera frames. Last time the report showed ~35 FPS live against a ~30 FPS camera; this check exists to prevent that.
- Report mean, standard deviation, p50, p95 and p99 for latency, and mean ± sd across repeats for FPS.
- **Significant** means at least a 10% improvement (FPS up, or mean/p99 latency down) **and** the means of the two configurations differ by more than 2 × the larger standard deviation. **Strong** means 25% or more.
- **Accuracy sanity check (every variant):** mean number of detections per frame and mean top-class confidence on the fixed scene must stay within 10% of the baseline. If not, the variant is changing what the model sees, so flag it and do not use it.

---

## 3. Folder layout

```
~/poster_experiments/
  LOG.md                 # running log: every gate, number and decision
  env/environment.md     # §2.2 record
  scripts/
    pipeline.py          # ONE script, variants selected by flags
    camera_ceiling.py    # capture-only loop
    cpu_thread_sweep.py  # Phase 1C
    run_batch.sh         # what the user runs in a clean terminal (HANDOFF)
    analyze.py           # raw CSVs -> data/summary.csv
    plots.py             # summary -> figures
  data/raw/<phase>/<variant>/run_<k>.csv
  data/summary.csv
  figures/
  RESULTS.md             # final numbers mapped to poster placeholders
```

**`pipeline.py` design rule:** one code path with flags (`--resize {cpu,isp}`, `--threads {single,pipelined}`, `--npu {sync,async}`, `--buffers N`, `--latest-only`, `--sink {display,headless}`, `--instrument {light,heavy}`, `--duration`, `--warmup`, `--out`). Each variant should differ from the previous one only in the component being tested.

**Per-frame CSV columns:** `frame_idx, sensor_ts_ns, t_got_frame_ns, t_pre_done_ns, t_infer_submit_ns, t_infer_done_ns, t_post_done_ns, t_sink_done_ns, n_dets, top_conf`. Light pass fills only `sensor_ts_ns`, `t_sink_done_ns`, `n_dets` and `top_conf`.

---

## 4. Phases

### Phase 0: Environment and sanity

1. Apply and record §2.2.
2. Check the hardware: Hailo detected (`hailortcli fw-control identify`), camera listed, PCIe link at Gen3 ×1.
3. From `rpicam-hello --list-cameras`, record every OV5647 sensor mode: size, maximum FPS, and whether it is cropped or binned.
4. Get the HEF's input size and output format from `hailortcli parse-hef` (expected 640×640; check whether NMS runs on the chip).
5. Write a 10 s smoke test of `pipeline.py` in baseline mode with detections drawn, and save one annotated frame to `figures/sanity_frame.jpg` for the user to look at.

**GATE 0:** hardware OK, Gen3 ×1 confirmed, camera modes listed, sanity frame shows correct boxes. If any check fails, stop and ask the user.

### Phase 1: Reference numbers (Fig 1 and the guaranteed fallback)

**1A. Vendor number.** Find Hailo's published FPS for this exact model on Hailo-8 (Hailo Model Explorer / Model Zoo page). Record the value, batch size, host machine, PCIe configuration, URL and access date. If you cannot reach the page, ask the user for the number. Do not guess.

**1B. NPU-only on our Pi.** `hailortcli benchmark <hef>` (or `hailortcli run <hef> --measure-latency` / `--measure-fps` if available), batch size 1, 3 repeats, under the §2.3 rules. Record FPS and hardware latency. This is "the chip alone, no camera, no Python".

**1C. CPU-only thread sweep (fallback Level D).** YOLOv11n PyTorch/Ultralytics on the CPU, fixed input images (not the camera), thread count 1, 2, 3, 4, 6 and 8, capping every thread pool (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `torch.set_num_threads`, `cv2.setNumThreads`). Record FPS and mean latency per thread count. The May 2026 report found ~2.5 FPS by default and ~4 FPS at the best setting, with gains stopping near 4 threads. Confirm or correct this with fresh data.

**1D. Camera ceiling.** `camera_ceiling.py`: capture only, no inference, for each candidate mode (at least 640×480, the 2×2 binned mode, and 1920×1080). Record delivered FPS and frame-to-frame spacing jitter.

**HANDOFF 1:** 1B, 1C and 1D go into `run_batch.sh phase1`.

**GATE 1:**
- Is the NPU-only FPS (1B) well above the camera ceiling for the chosen mode? If yes, the NPU is not the limit, which is the poster's story. If no (unexpected), stop and ask the user.
- **Choose the camera mode for all later phases.** The baseline must not already sit at the camera ceiling, or no FPS improvement can show. Prefer a full-field-of-view binned mode whose ceiling is clearly above the expected baseline FPS. If every mode's ceiling is close to the baseline, use the fastest mode, and in Phase 3 judge improvements by latency rather than FPS. Log the choice and why.
- Fallback Level D data now exists. Make a draft Fig 3-D plot.

### Phase 2: Baseline (B0) and per-stage breakdown (Fig 2)

**B0 definition (deliberately straightforward, as a typical first implementation would be):** a single thread, all sequential. Capture a frame at the chosen mode's full output size → resize/letterbox to the HEF input size **on the CPU** (OpenCV) → **blocking** inference call → post-process/decode → draw boxes → sink. Default camera buffer count.

Run a heavy pass ×3 and a light pass ×3 (**HANDOFF 2**).

**Stages to report (heavy pass):**
1. Capture wait: `t_got_frame − sensor_ts` (includes exposure, readout, ISP and queueing)
2. Pre-process: `t_pre_done − t_got_frame`
3. NPU inference: `t_infer_done − t_infer_submit` (plus any gap before submit)
4. Post-process: `t_post_done − t_infer_done`
5. Draw + sink: `t_sink_done − t_post_done`

**GATE 2:**
- Write the stage table (mean, sd, p99 ms) to `LOG.md`. Name the slowest stage.
- Compute NPU busy fraction ≈ mean inference ms ÷ mean frame period. A low value means the NPU sits idle, which is the "fast chip, slow device" evidence.
- Check whether B0 FPS is below the camera ceiling (see Gate 1).
- Set the priority order for Phase 3 from the data:
  - Large pre-process time → O1 first
  - Stages that could overlap but run one after another → O2
  - Pipeline waits on the NPU → O3
  - Capture wait longer than one frame period (stale frames queuing) → O4
- Draft Fig 2 and Fig 1 (all Fig 1 bars except "optimized").

### Phase 3: Optimizations (Fig 3), added one at a time

Add each change **on top of the best configuration so far**. After each one: smoke test, then an official light pass ×3 (**HANDOFF**, batches can be grouped), the accuracy sanity check, and then the significance test against the previous step and against B0. Keep a change only if it is significant or neutral and makes the next change possible. Otherwise revert it and log why.

**O1: Resize in camera hardware (ISP).** Ask Picamera2 for the main stream at (or close to) the model's input size, so the CPU does no resize, keeping the full field of view from the chosen sensor mode. If the aspect ratio differs (4:3 vs. 1:1), either let the ISP output 640×480 and pad to 640×640 on the CPU (cheap) or crop. Do not stretch the image, since that changes what the model sees. Expect pre-process ms to fall.

**O2: Pipelined threads.** Capture, inference and post-process+sink run in separate threads, connected by queues of size 1–2. Measure throughput and latency. If Python's GIL limits overlap (CPU at about 100% on one core, little gain), try `multiprocessing` with shared-memory frames. This is fallback Level C, so give it extra care: run 5 repeats.

**O3: Non-blocking NPU calls.** Use HailoRT's async API (`create_infer_model` → `configure()` → `wait_for_async_ready` → `run_async` with a callback, checked against the installed version) with 2–3 frames in flight. More frames in flight can raise throughput but also raise latency. Report both, and choose the in-flight count by the best p99 latency at no FPS loss.

**O4: Always the newest frame.** Smallest stable camera buffer count (try 2–4), and a "latest-only" slot between capture and inference that overwrites old frames instead of queuing them. Expect mean and p99 latency to drop; FPS may stay the same.

**O5 (optional, only if time allows): CPU placement.** Pin threads to cores (`os.sched_setaffinity`) and cap library thread pools to 1 inside the pipeline. Keep it only if significant.

**GATE 3 (after each O):** apply the keep/revert rule and log the numbers. After the last O, choose the fallback level from the table in §0 and say which one in `LOG.md`.

**Final confirmation run (HANDOFF):** B0 and the final configuration, light pass ×5 each, run back to back in one session. These are the numbers the poster quotes. Also run a heavy pass ×3 of the final configuration for the "after" bar in Fig 2.

### Phase 4: Figures and results

**Figure style (all):** matplotlib; save as PDF (vector) and PNG at 300 dpi in `figures/`. Make them **wide and short** to fit the poster's reserved boxes: Fig 1 about 33 × 9 cm, Fig 2 about 33 × 6 cm, Fig 3 about 33 × 8 cm (width × height). All text at least 18 pt at that size. Plain white background, no chart titles (the poster caption is the title), units on every axis, colour-blind-safe palette, one strong colour for "ours/optimized" and grey for everything else. Show error bars (sd across repeats) wherever there are repeats.

- **Fig 1:** horizontal bars, top to bottom: vendor benchmark (label the host), NPU-only on Pi 5, live pipeline B0, live pipeline optimized. Camera ceiling for the chosen mode as a dashed vertical line, labelled. Value labels in FPS on each bar.
- **Fig 2:** horizontal stacked bar(s) of mean ms per stage: one bar for B0, and a second for the final configuration if available. Label each segment with its ms; highlight the slowest stage. (The poster may later redraw this as a pipeline diagram, so also save the table.)
- **Fig 3:** two side-by-side panels sharing the x-axis of steps (B0, +O1, +O2, …). Left: FPS. Right: latency, with mean and p99 shown as bars or markers. For fallback levels B–D, keep the same style with fewer steps.

**`RESULTS.md`:** a table mapping every poster placeholder to its value and source file:

| Placeholder | Value | Source |
|---|---|---|
| Vendor benchmark FPS | | 1A |
| NPU alone on our board, FPS | | 1B |
| Live pipeline FPS (B0) | | Phase 2, light pass |
| Slowest stage (B0) | | Phase 2, heavy pass |
| FPS before → after | | Final confirmation run |
| Mean latency before → after (ms) | | Final confirmation run |
| p99 latency before → after (ms) | | Final confirmation run |
| Profiler overhead (ms) | | Light vs. heavy pass |
| Fallback level used | | Gate 3 |

Also include, in plain words: the camera mode used and why, the sink used, which changes were kept or reverted and why, and anything surprising.

---

## 5. Do not

- Change the model, HEF, input size or batch size for live-pipeline runs.
- Overclock, or change cooling between runs.
- Use smoke-test numbers, or a single lucky run, in any figure.
- Report FPS above the number of distinct camera frames.
- Mix display and headless sinks in one comparison.
- Delete or overwrite raw data. A rerun gets a new run number.
- Claim a cause (e.g. "PCIe is the bottleneck") that the data doesn't show. Write it as a hypothesis in `LOG.md`.

---

## 6. Hand back to the user when done

Send: `RESULTS.md`, the three figures (PDF + PNG), `data/summary.csv`, `LOG.md` and `env/environment.md`. The poster layout will be revised around these figures afterwards.
