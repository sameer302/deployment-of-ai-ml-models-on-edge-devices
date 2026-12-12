# LOG: Pi 5 poster pipeline experiments

Every gate, number and decision, newest at the bottom. Protocol: `PROTOCOL.md`.

## 2026-12-11: set-up decisions (agreed with user)

- **Chip:** Hailo-8L (the one attached), not Hailo-8 as the protocol first said. HEF
  `hailo8l_npu/yolov11n.hef`, sha256 `93396b9c...bb4fa`. The vendor figure in 1A must be the Hailo-8L number.
- **Sink:** `display` (HDMI monitor, OpenCV window via Xwayland `DISPLAY=:0`) for every run in a comparison.
- **Scene:** fixed and taped by the user. Ambient temperature kept fixed by the user.
- **Software:** existing `venv_vision` only; nothing new installed.
- **Location:** `bottleneck_analysis/pi5_poster_pipeline/` (protocol moved here as `PROTOCOL.md`).

## Phase 0: environment and sanity

Checks done (details in `env/environment.md`):
- Hailo detected: HAILO8L, FW 4.23.0. OK
- PCIe: Gen3 (8.0 GT/s) x1. OK
- Camera: OV5647 listed with 4 modes (640x480 @62.5, 1296x972 @46.3, 1920x1080 @32.8, 2592x1944 @15.6). OK
- HEF: input 640x640x3 UINT8; NMS runs on chip (score 0.20, IoU 0.70). OK
- CPU governor is `ondemand`: to be set to `performance` by `run_batch.sh` before official runs.
- SoC 46.1 °C idle, throttled=0x0.

### Camera exposure (decision)
Auto-exposure on the scene picked ExposureTime 33.2 ms, gain 2.94, which forces 30 fps in every mode (frame
duration 33.3 ms), hiding each mode's real maximum (1296x972: 21.58 ms = 46.3 fps; 640x480: 16.0 ms = 62.5 fps).
Fixed for all runs: **AeEnable off, ExposureTime 15000 us, AnalogueGain 6.5** (same exposure x gain as AE:
33.2 x 2.94 ~ 15 x 6.5), FrameDurationLimits = mode minimum. 15 ms is shorter than every mode's frame duration,
so one setting serves whichever mode Gate 1 picks. Gain is within the 1-16 range.

### Clock check
SensorTimestamp is CLOCK_MONOTONIC: frames are received 15-24 ms after it (always positive). Latency
`t_sink_done - SensorTimestamp` therefore includes exposure/readout, ISP and queueing.

### Smoke test (10 s, NOT for figures): `data/smoke/phase0_B0_heavy_1.*`
B0, mode 1296x972, CPU resize, single thread, sync NPU, 6 buffers, display, heavy pass.
Camera locked as intended (first frame: exposure 14994 us, gain 6.5, frame duration 21581 us).
35.0 fps delivered, 351/351 distinct sensor timestamps. Stage means: capture wait 40.1, pre 2.5, NPU 15.7,
post 0.4, draw+sink 6.8 ms; e2e 65.5 ms (p99 76.0). 3.4 dets/frame, top conf 0.90.
Sanity frame `figures/sanity_frame.jpg`: boxes correctly placed (person 0.90, chair 0.86, notebook as
"laptop" 0.47).

**GATE 0:** hardware OK, Gen3 x1 OK, camera modes listed, boxes correct. Open issue: a person was in the
frame during the smoke test; the scene must be static for official runs (asked the user).

Second smoke test after the user set the scene (`data/smoke/phase0_B0_heavy_2.*`): 34.1 fps, 342/342
distinct, e2e 66.4 ms (p99 77.1), 5.04 dets/frame. Sanity frame still shows a seated person (0.65) behind the
desk; dets/frame changed 3.4 -> 5.0 between the two smoke runs. Raised with the user again: Phase 1 does not
depend on scene content, Phase 2 onwards does.

Fixes from the smoke tests:
- `pipeline.py` segfaulted (exit 139) at exit when Python destroyed the HailoRT objects implicitly (both
  sinks). Fixed with explicit `cim.shutdown()` + `VDevice.release()` at the end of `main()`: exit 0.
- Summary prints flushed (the line was lost with the segfault).

User decisions 2026-12-11: ambient temperature not recorded; no slides for this study, figures only;
CPU sweep with BOTH PyTorch (as the protocol and the May 2026 report) and NCNN (realistic CPU runtime).

## Phase 1: reference numbers

### 1A vendor number (Hailo Model Zoo, accessed 2026-12-11)
Source: https://github.com/hailo-ai/hailo_model_zoo/blob/master/docs/public_models/HAILO8L/HAILO8L_object_detection.rst
(master branch; compiled-model path `ModelZoo/Compiled/v2.20.0/hailo8l/`).
yolov11n on HAILO8L: **157 FPS at batch size 1**, 370 FPS at batch 8; input 640x640x3; float mAP 39.0,
hardware mAP 37.5. Host: Intel Core i5-9400 @ 2.90 GHz; "PCIe Gen 3 x 4 lanes, room temperature";
Dataflow Compiler v2.20.0. The page does not say how FPS was measured or whether NMS is included.
Note: our Pi has PCIe Gen3 **x1** and the HEF is multi-context (5 contexts, so weights are reloaded over PCIe every
frame). Hypothesis (to test, not a claim): the x1 link explains much of the gap between 157 and our NPU-only FPS.

### Preparation (smoke tests, NOT for figures)
- `hailortcli benchmark -t 3`: hw_only 77.8 fps, streaming 77.8 fps, HW latency 11.46 ms.
- `cpu_thread_sweep.py` (5 s): torch 1 thread 2.29 fps, 4 threads 3.38 fps; ncnn 1 thread 7.39 fps,
  4 threads 12.02 fps; 3.9-4.0 dets/image on both backends (pre/post identical, from R-TOD `infer.py`).
  Inputs: Ultralytics `bus.jpg`, `zidane.jpg` copied to `data/inputs/`.
- **Camera runs 8.0% faster than libcamera's nominal frame duration, in every mode.** SensorTimestamp
  spacing vs. reported FrameDuration: 640x480 14.82 vs 16.00 ms; 1296x972 19.98 vs 21.58 ms;
  1920x1080 28.23 vs 30.48 ms (ratio 1.080 in all three). Delivered fps measured with Python's clock agrees
  (67.5 fps at 640x480). Hypothesis: pixel-rate mismatch in the OV5647 driver. Consequence: camera ceilings
  must come from measurement (1D), never from the mode list; real ceilings ~67.5 / 50.0 / 35.4 fps. The
  "50 fps" in a 2 s headless smoke run was the true camera rate, not buffer draining.
- `run_batch.sh` helpers tested in the scratchpad (run numbering, failure logging, @OUT@ substitution).

### Deviations from the protocol (user decisions 2026-12-11)
- **Shorter runs:** 5 s warm-up + 20 s measured (protocol: 10 + 60 s); `hailortcli benchmark -t 20`.
  3 repeats kept (needed for the sd and the significance rule). 2592x1944 dropped from 1D (not a candidate
  mode; the protocol asks for 640x480, the binned mode and 1080p). Reason: the first plan took ~75-90 min.
  If the sd across repeats is above 5% of the mean, the extra repeats rule still applies.
- **Accuracy check is no longer a gate.** The study is about inference/pipeline performance. n_dets and
  top_conf are still recorded (no cost) and reported only as a sanity note, e.g. to spot a variant that
  crops or stretches the image. Consequence: the scene no longer needs to be free of people; it should
  still not change much between runs, because box count slightly changes post-process and draw time.

**HANDOFF 1:** `run_batch.sh phase1`: per repeat (x3, interleaved): 1B hailortcli benchmark (20 s per mode),
1D ceiling for 640x480, 1296x972, 1920x1080, 1C torch and ncnn at 1, 2, 3, 4, 6, 8 threads.
Expected ~25-35 min including cooling waits.

### Phase 1 results (official, `data/raw/phase1/`, batch 2026-12-11 16:51-17:36)
48/48 runs ok, exit 0, throttled 0x0 before and after every run; governor performance; PCIe 8 GT/s x1;
HEF sha256 matches. SoC 48.3-51.6 C before runs. Largest fps sd across repeats = 0.35% of the mean, so
3 repeats are enough everywhere. Numbers from `data/summary.csv` (mean +- sd over 3 repeats, 20 s each):

| Measurement | Result |
|---|---|
| 1B NPU only (`hailortcli benchmark`, batch 1) | streaming **77.88 +- 0.00 fps**, hw_only 77.87 fps, HW latency **11.46 ms** |
| 1D ceiling 640x480 | **67.49 fps** (sensor spacing sd 0.00 ms, receive spacing sd 0.24 ms) |
| 1D ceiling 1296x972 (2x2 binned, full FOV) | **50.04 fps** (receive spacing sd 0.31 ms) |
| 1D ceiling 1920x1080 (cropped) | **35.43 fps** (receive spacing sd 0.40 ms) |

1C CPU only (fps; mean latency ms):

| Threads | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| PyTorch fps | 2.29 | 2.99 | 3.44 | **3.58** | 3.09 | 3.11 |
| PyTorch latency | 437.0 | 334.7 | 290.6 | 279.5 | 324.0 | 321.5 |
| NCNN fps | 7.43 | 10.98 | 11.83 | **12.87** | 10.79 | 10.91 |
| NCNN latency | 134.6 | 91.1 | 84.5 | 77.7 | 92.6 | 91.7 |

May 2026 report check: "~2.5 fps default, ~4 fps best, gains stop near 4 threads". Confirmed that gains stop
at 4 threads (= 4 cores; 6 and 8 threads are slower for both backends). Corrected: PyTorch best is 3.58 fps
(not ~4) and 1 thread gives 2.29 fps. Note the May report's "default" setting is not known here, so 2.5 is
not directly comparable. NCNN is 3.6x faster than PyTorch at its best (12.87 vs 3.58 fps).
Detections: 4.00 per image on both backends (same pre/post code).

### GATE 1
- **NPU vs camera:** NPU-only 77.9 fps is above every camera ceiling (67.5 / 50.0 / 35.4 fps) and 1.56x the
  1296x972 ceiling. The NPU is not the limit: the poster story holds.
- **Gap to vendor:** 77.9 fps on our Pi vs Hailo's 157 fps (i5-9400 host, PCIe Gen3 x4) = 50%. Hypothesis
  only (not tested): the x1 link vs x4, with a 5-context HEF that reloads weights every frame.
- **Camera mode for all later phases: 1296x972** (2x2 binned, full field of view). Reasons: the protocol
  prefers a full-FOV binned mode; its ceiling (50.0 fps) is clearly above the expected baseline (smoke tests
  34-35 fps), leaving ~43% headroom for FPS gains; NPU-only (77.9) is well above it, so the camera, not the
  NPU, caps the best case. 640x480 rejected: its 67.5 fps ceiling is within 15% of the NPU-only 77.9 fps,
  so the NPU would also cap it, and it is a 4x4 skipped/binned mode. 1080p rejected: cropped field of view
  and its 35.4 fps ceiling is at the baseline, so no FPS gain could show.
- **Fallback Level D exists:** draft `figures/fig3D_cpu_thread_sweep.pdf/.png` (FPS and mean latency vs
  threads, NCNN highlighted, PyTorch grey; p99 omitted because it is within 10 ms of the mean everywhere).

## Phase 2: baseline B0

B0 = `--mode 1296x972 --resize cpu --threads single --npu sync --sink display`, default 6 camera buffers,
exposure 15000 us / gain 6.5. Light-pass smoke test OK (5 s: 33.5 fps, 168/168 distinct, not for figures).

**HANDOFF 2:** `run_batch.sh phase2`: B0 heavy x3 and B0 light x3, interleaved, 5 s + 20 s each (~3-5 min).

## Extra test: PCIe Gen2 vs Gen3 (user decision 2026-12-11, not in the protocol)
Hypothesis: the PCIe x1 link limits NPU-only FPS (77.9 fps at Gen3 x1 vs Hailo's 157 fps at Gen3 x4; the
HEF has 5 contexts, so weights cross the link every frame). Test: force the link to Gen2 (5 GT/s, half the
bandwidth), rerun 1B x3 (`run_batch.sh pcie_gen2`), restore Gen3. If FPS drops roughly in proportion, the link
is the limit; if it barely changes, it is not. Phase 2 and later refuse to run unless the link is Gen3.

### PCIe Gen2 result (`data/raw/pcie_gen2/`, 3/3 runs ok, link confirmed 5.0 GT/s x1, restored to Gen3 after)
| Link | NPU-only fps (streaming) | HW latency |
|---|---|---|
| Gen3 x1 (8 GT/s) | 77.88 +- 0.00 | 11.46 ms |
| Gen2 x1 (5 GT/s) | 45.43 +- 0.00 | 19.76 ms |

Halving the link bandwidth cut NPU-only FPS by 42% (frame time 12.84 -> 22.01 ms). **The hypothesis is
supported: on the Pi 5 the PCIe x1 link is the main limit on NPU-only throughput.** Two-point linear model
(estimate, not a measurement): frame time = C + X / bandwidth, with effective bandwidth ratio Gen3/Gen2 = 1.97
(128b/130b vs 8b/10b coding) gives C ~3.4 ms fixed and X ~9.5 ms link-dependent at Gen3 x1 (~74% of the frame
time). Scaling X to x4 predicts ~5.7 ms, ~174 fps, the same order as Hailo's 157 fps on a x4 PC host. Not
claimed as exact (different host, only two points, assumes linear lane scaling).

## Phase 2 results (`data/raw/phase2/`, 6/6 runs ok, throttled 0x0, governor performance, Gen3 x1)
B0 at 1296x972, display sink, 3 heavy + 3 light runs (5 s + 20 s each). Spread across repeats <= 0.23% of fps.

| | Light pass (Fig 1, 3) | Heavy pass (Fig 2) |
|---|---|---|
| FPS | **36.01 +- 0.07** | 35.97 +- 0.08 |
| Latency mean | **64.7 +- 0.1 ms** | 64.8 +- 0.2 ms |
| Latency p50 / p95 / p99 | 64.7 / 74.0 / **74.9** ms | 64.7 / 74.1 / 75.0 ms |
| Frames shown / distinct / camera frames in window | 721 / 721 / 1002 | 720 / 720 / 1002 |

- **Profiler overhead** (heavy minus light, mean latency): +0.1 ms; FPS -0.04. Negligible.
- **Duplicate check:** every shown frame is a distinct camera frame; 28% of camera frames are skipped
  (consecutive shown frames are 1 or 2 sensor frames apart, never more).
- Dets/frame 4.95-5.02, top conf 0.824 (sanity note only).

Stage table, heavy pass (mean over 3 runs; per-run sd / p99 in `data/summary.csv`, table in
`figures/fig2_stage_table.csv`):

| Stage | Mean ms | Within-run sd | p99 ms |
|---|---|---|---|
| Capture wait (sensor_ts -> frame copied) | 40.04 | 5.88 | 50.45 |
| -- of which floor (1st percentile: readout + ISP + copy) | 30.52 | | |
| -- of which waiting in buffer (mean - floor) | 9.52 | | |
| Pre-process (CPU letterbox 1296x972 -> 640x640, BGR->RGB) | 2.29 | 0.13 | 2.85 |
| Queue to NPU (bindings creation) | 0.51 | 0.04 | 0.62 |
| NPU inference (sync `run`) | **14.86** | 0.06 | 15.03 |
| Post-process (NMS output parse) | 0.35 | 0.03 | 0.47 |
| Draw + display (1296x972 frame, imshow) | 6.71 | 0.52 | 9.13 |
| End to end | 64.8 | 6.0 | 75.0 |

### GATE 2
- **Slowest stage: NPU inference, 14.9 ms** (of which 11.5 ms is the chip's HW latency, so ~3.4 ms is host /
  Python / transfer overhead around the call). Second: draw + display, 6.7 ms. The biggest latency share is
  capture wait (40 ms), but 30.5 ms of it is the floor of readout + ISP + copy that no pipeline change in
  software can remove; only ~9.5 ms is the frame waiting for the busy loop.
- **Loop cycle 27.8 ms** vs camera period 20.0 ms: the single loop does 24.7 ms of work per frame
  (pre + queue + NPU + post + draw) in series, plus waiting for the next frame, so it can only take every
  1.4th frame.
- **NPU busy fraction:** 14.86 / 27.8 = **0.53** (call time), or 11.46 / 27.8 = **0.41** of pure HW time.
  The NPU sits idle about half the time: "fast chip, slow device" evidence.
- **B0 vs camera ceiling:** 36.0 / 50.0 fps = 72% of the camera's frames; headroom for FPS gains: +39%.
  Latency 64.7 ms vs a floor of ~30.5 (capture) + 11.5 (NPU HW) + a few ms = ~45 ms.
- **Correction of an earlier guess:** frames do NOT pile up in the 6 camera buffers. Picamera2 hands out the
  newest completed frame (gaps are at most 2 sensor frames), so the stale-frame wait is bounded by one frame
  period (mean 9.5 ms). O4 can win at most ~10 ms in the single loop; it matters more once threads and queues
  are added (O2), because queues can hold old frames.

**Phase 3 priority (from the data, rules in PROTOCOL §4 Gate 2):**
1. **O2 pipelined threads first.** The stages run one after another (24.7 ms of serial work > 20 ms frame
   period), and no single stage is longer than 20 ms (largest: NPU 14.9). Overlapping them should let the
   pipeline reach the camera ceiling (~50 fps, +39%). Highest expected gain.
2. **O4 newest frame** right after O2: the inter-thread queues add waiting; the latest-only slot should keep
   latency near the floor.
3. **O1 ISP resize:** pre-process is only 2.3 ms, but ISP output at 640x480 also shrinks the copy (inside the
   30.5 ms floor) and the draw + display stage (6.7 ms on a 1296x972 frame). Expected: lower latency and CPU,
   small FPS effect once O2 is in. Note: O1 makes the displayed image 640x480 instead of 1296x972.
4. **O3 async NPU:** after O2, the NPU thread (14.9 ms) is not the limit at 50 fps; O3 may trim the ~3.4 ms
   host overhead per call. Lowest expected gain.
The protocol's default order was O1 -> O2 -> O3 -> O4; the data says O2 -> O4 -> O1 -> O3 (logged deviation,
allowed by Gate 2's "set the priority order from the data").

Drafts: `figures/fig1_gap.*` (vendor 157, NPU alone 78, live baseline 36, camera ceiling 50 dashed; the
"optimized" bar is added after the final run) and `figures/fig2_stages.*` (B0 stacked stages, NPU highlighted).

### Correction to Gate 2 (capture floor)
The O2 smoke test showed capture waits of 23-25 ms, below the "30.5 ms floor" estimated from B0's 1st
percentile. That estimate was wrong: in the single loop even the fastest frames waited. The floor is now
taken from Phase 1D (capture-only loop, always waiting for the camera): **1296x972: 23.27 ms** (runs 23.28,
23.28, 23.24; 640x480: 15.30; 1920x1080: 32.00). Corrected B0 split of the 40.04 ms capture wait:
**23.27 floor + 16.77 waiting for the busy loop** (not 30.5 + 9.5). `plots.py` / Fig 2 now use the 1D floor.
The Gate 2 priority order is unchanged; the case for O2 is stronger (16.8 ms of waiting to remove).

## Phase 3

### O2 pipelined threads: smoke test (13 s, NOT for figures; `data/smoke/phase3_O2_*`)
`--threads pipelined` (capture+pre thread -> NPU thread -> post+draw+display on the main thread, queues of 2).
Heavy: 50.04 fps, 501/501 distinct, every sensor gap = 1 frame (no camera frame skipped), latency 53.6 ms
(p99 57.3). Light: 50.04 fps, 53.4 ms (p99 56.7). No errors, exit 0. Stage means (heavy): capture wait 24.6
(floor 23.3, so ~1.4 ms waiting), pre 2.9, queue to NPU 1.1, NPU 15.8, post 0.7, draw + display 8.4 ms.
Stages are slower than in B0 (NPU 14.9 -> 15.8, draw 6.7 -> 8.4) because threads share the CPU, but they
overlap, so throughput reaches the camera ceiling.
Batch: `run_batch.sh phase3_O2` = O2 light x5 + O2 heavy x3, interleaved (~4 min).
(Superseded: that batch was never run; replaced by the grouped `phase3` batch below.)

### O4, O1, O3 smoke tests (13 s each, NOT for figures; scratchpad, room lights OFF)
All at the camera ceiling, 50.04 fps, no errors. Latency mean / p99 (ms):
| variant | mean | p99 |
|---|---|---|
| O2 (reference) | 53.6 | 57.3 |
| O2 + O4 latest-only, buffers default / 4 / 3 / 2 | 53.4 / 54.0 / 53.5 / 53.7 | 57.4 / 58.2 / 56.9 / 58.5 |
| O2 + O4 (b3) + O1 ISP resize | 46.5 | 49.1 |
| + O3 async, inflight 2 / 3 | 45.9 / 45.9 | 48.1 / 48.2 |
O4: no effect (O2 already keeps up with the camera, so nothing piles up to skip). O1: about -7 ms (pre
2.9 -> 1.1, draw 8.4 -> 4.6, capture wait 23.5); ISP output checked: same ScalerCrop [16,6,2592,1944],
letterbox 80 px top/bottom, no stretch. O3: about -0.6 ms, inside noise at smoke length.

### Lighting check (user question 2026-12-11)
The smoke tests above ran with room lights off (Lux 65 vs 138-204 in the afternoon; 0.1-0.6 dets/frame vs ~5).
Exposure is locked (15 ms, gain 6.5), so camera timing does not depend on light; only box count changes.
From B0_heavy official data (n_dets 3-7): NPU 14.85-14.87 ms (0.002 ms/box), post 0.35 ms flat, draw +
display +0.056 ms/box. Lights on vs off ~0.3 ms, below every effect tested except O3/O4.
Official data not affected: 1B and Gen2 use random data, 1D only times frames, 1C uses fixed images, Phase 2
ran 19:42-19:48 with lights on. Decision: lights on for every later batch and B0 rerun inside the Phase 3
batch as same-session reference. Check with lights back on (7 s, Claude Code open, not official):
Lux 181, exposure 14994 us, gain 6.5, 4.68 dets/frame, top conf 0.83, same scene.

### Grouped Phase 3 batch (user decision 2026-12-11)
`run_batch.sh phase3`: O2_light x5; B0_light, O2O4_light, O2O4O1_light, O2O4O1O3_light, O2O1_light,
O2O1O3_light x3 each; light pass only, interleaved, 23 runs (~15 min). Both ladders (with and without O4)
so O4 can be kept or reverted from official data. B0_light here is the same-session reference; Fig 1 keeps
the Phase 2 B0 (`plots.py summary()` takes the first occurrence, phase2 before phase3).

## Phase 3 results (`data/raw/phase3/`, 23/23 runs ok, throttled 0x0, governor performance, Gen3 x1)
Batch 2026-12-11 23:48 to 2026-12-12 00:29, room lights on (dets/frame 4.7-5.3 in every variant).
Mean ± sd over runs (O2 n=5, others n=3):
| variant | FPS | latency mean (ms) | p99 (ms) |
|---|---|---|---|
| B0 (same-session reference) | 36.13 ± 0.08 | 64.45 ± 0.14 | 74.60 ± 0.10 |
| O2 | 50.05 ± 0.00 | 53.07 ± 0.46 | 56.22 ± 0.54 |
| O2 + O4 | 50.03 ± 0.03 | 52.58 ± 0.06 | 55.21 ± 0.23 |
| O2 + O4 + O1 | 50.05 ± 0.00 | 44.72 ± 0.18 | 46.95 ± 0.02 |
| O2 + O4 + O1 + O3 | 50.05 ± 0.00 | 44.75 ± 0.17 | 46.87 ± 0.24 |
| O2 + O1 | 50.05 ± 0.00 | 45.03 ± 0.23 | 47.33 ± 0.17 |
| O2 + O1 + O3 | 50.05 ± 0.00 | 44.89 ± 0.15 | 47.11 ± 0.09 |
Phase 3 B0 matches Phase 2 B0 (36.01 fps, 64.73 ms): the session and lighting did not shift the baseline.
In every O2 variant 1001-1002 distinct frames of ~1002 camera frames: no frame skipped.

### GATE 3 (§2.4 rule: >= 10% better AND difference > 2x the larger sd)
- **O2 keep.** vs B0: FPS +38.5% (strong), mean latency -17.7%, p99 -24.6%, all significant. FPS = camera ceiling.
- **O4 revert.** vs O2: FPS 0%, mean -0.9%, p99 -1.8%, not significant. Reason: with O2 the pipeline keeps up
  with the camera, so no old frames queue up for latest-only to skip.
- **O1 keep.** vs O2: mean -15.2%, p99 -15.8%, significant (same on the O4 path: -14.9% / -15.0%). Removes the
  CPU resize and makes the frame smaller to copy and draw.
- **O3 revert.** vs O2+O1: mean -0.3%, p99 -0.5%, not significant (same with O4). Reason: frames arrive every
  20 ms and the NPU needs ~15 ms, so a second frame in flight never has anything to overlap with.
- **Final configuration = B0 + O2 + O1** (`--threads pipelined --resize isp`, sync NPU, default buffers).
  vs B0: FPS 36.1 -> 50.0 (+38.5%), mean 64.5 -> 45.0 ms (-30.1%), p99 74.6 -> 47.3 ms (-36.6%), all strong.
- **Fallback level A** (two changes significant: O2 and O1). Fig 3 staircase B0 -> +O2 -> +O1; O4 and O3 are
  reported as tested with no effect.
- FPS is now at the camera ceiling (50.04); latency (45 ms) is about the sum of one frame's stages (capture
  floor 23.3 + NPU ~15 + pre/post/draw ~6), so no waiting is left in the pipeline.
Next: final confirmation run (B0 and FINAL light x5 back to back, FINAL heavy x3).

### Final confirmation batch and figure drafts (2026-12-12)
`run_batch.sh final`: B0_light and FINAL_light (B0 + O2 + O1) x5 each, alternating, plus FINAL_heavy x3;
13 runs. `plots.py summary()` now takes a variant from the `final` phase when it exists (the numbers the
poster quotes), else phase1/phase2/phase3 in that order.
- `figures/fig3_staircase.*` (Level A): B0 -> +O2 -> +O1 from the Phase 3 batch (all steps in one session);
  FPS with camera ceiling, latency mean bars with p99 ticks. Caption must say O4 and O3 were tested and reverted.
- `figures/fig1_gap.*`: optimized bar drawn from phase3 O2O1_light until FINAL_light exists (draft).
- `figures/fig2_stages.*`: "after" bar waits for FINAL_heavy. Note for it: with O1 the camera output is
  640x480, so the 1296x972 capture floor from Phase 1D (full-size output) may be slightly too high for FINAL.

## Final confirmation run (`data/raw/final/`, 13/13 runs ok, throttled 0x0, governor performance, Gen3 x1)
Batch 2026-12-12 01:09 to 01:28, lights on (dets/frame 4.9-5.1). B0 and FINAL alternated.
| variant | n | FPS | latency mean | p99 | within-run sd |
|---|---|---|---|---|---|
| B0_light | 5 | 36.12 ± 0.04 | 64.55 ± 0.15 | 74.74 ± 0.22 | 5.95 |
| FINAL_light | 5 | 50.04 ± 0.004 | 45.05 ± 0.19 | 47.32 ± 0.14 | 1.08 |
| FINAL_heavy | 3 | 50.05 | 44.82 | 47.17 | 1.14 |
FPS +38.6%, mean latency -30.2%, p99 -36.7%: all strong. Matches Phase 3 (O2O1: 50.05 fps, 45.03 / 47.33 ms).
FINAL stages (heavy, ms): capture wait 23.50 (floor 23.27 + 0.24 wait), pre 0.89, queue 0.56, NPU 14.94,
post 0.47, draw + display 4.46; NPU busy 0.75. The floor comes from the 1296x972 full-size capture loop;
the final pipeline outputs 640x480, so its true floor may be slightly lower and its wait slightly higher.
Either way the wait is under about 1 ms. Profiler overhead for FINAL not measurable (heavy 0.23 ms faster).
Final figures drawn (`plots.py`): fig1_gap, fig2_stages (rows respaced), fig3_staircase, fig3D. `RESULTS.md` written.

### Figure restyle (user request 2026-12-12)
Text reduced to 10-12 pt at 24 cm width (protocol asked >= 18 pt at 33 cm; deviation by user request, the
figures scale up on the poster). Fig 1: values beside each bar end, ceiling label beside its line. Fig 2: one
colour per stage with a legend, values inside segments >= 3 ms, smaller stages listed under their own bar,
frame waiting hatched. Fig 3: latency mean and p99 as side-by-side bars with a legend, one-decimal values.
Fig 3 uses the Phase 3 session (baseline 64.4 ms); the text quotes the final run (64.5 ms).

### Figures regenerated to the poster spec (user, 2026-12-12)
Print size 13x3.6 / 12x4 / 12.5x3.7 in, 300 dpi, all text 22 pt, saved without cropping. Blue = optimized,
grey = baseline/reference in every figure. Fig 1: two-line bar labels, step changes (-50%, -54%, +39%).
Fig 2: pre + queue + post merged into "Other CPU", "Frame waiting" highlighted orange (16.8 -> 0.2 ms), NPU
grey, one-row legend, "small stages" rows removed, "Draw + display" shortened to "Display". Fig 3: mean
latency bars (grey, grey, blue) with black p99 ticks, % change on final bars, x labels "+ O2 threads",
"+ O1 ISP resize". Consistency: Fig 1 and Fig 3 baseline/final now from the final run (64.5 / 74.7 ->
45.0 / 47.3 ms); Fig 3's O2 step from phase3; Fig 2 from the heavy (per-stage) runs, totals 64.8 / 44.8,
stated in the caption material (RESULTS.md). Fig 3-D unchanged.

### Figures reverted (user, 2026-12-12)
The print-size / 22 pt version (commit a6aea03) was reverted: `scripts/plots.py`, `figures/fig1-3.*` and
`figures/README.md` restored from commit 8ac87f4 (10-12 pt at 24 cm, per-stage colours in Fig 2, mean and
p99 side-by-side bars in Fig 3, Fig 3 all from Phase 3). The user found the earlier figures better.
Captions and the number-consistency note in RESULTS.md and DISCUSSION_NOTES.md updated to match.
