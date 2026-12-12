# Discussion notes: Pi 5 + Hailo-8L live detection pipeline

These notes record the questions raised while running the study and the answers we reached, in the order
they came up. They are written for two uses: recording the results, and explaining them at the poster.
Exact numbers, run times and deviations are in `LOG.md`; the final quoted numbers will be in `RESULTS.md`.
The poster's quoted numbers are collected in `RESULTS.md`.

## 1. What the study asks

Hailo publishes 157 FPS for YOLOv11n on the Hailo-8L. A live camera pipeline on a Raspberry Pi 5 with the
same chip reaches far less. The study measures where the gap comes from, which stage of the pipeline costs
the most time, and how much of the gap software changes can win back.

Setup: Raspberry Pi 5 (16 GB), Hailo-8L M.2 on the Pi's PCIe Gen3 x1 link, OV5647 camera, YOLOv11n compiled
for the Hailo-8L (HEF, batch 1), output shown on an HDMI monitor. Camera exposure is fixed (15 ms, gain 6.5)
so that the camera's frame rate does not depend on room light.

## 2. How the pipeline is judged

We use two yardsticks, because throughput and latency have different limits.

**Throughput (FPS).** The best a live pipeline can reach is the slower of the camera and the NPU:
best FPS = min(camera ceiling, NPU alone). The NPU alone gives 77.9 FPS and the camera ceiling at
1296x972 is 50.0 FPS, so the camera is the hard limit. The score is delivered FPS divided by 50.

**Latency.** Latency is the age of a frame when its boxes appear on screen, measured from the sensor
timestamp to the moment the frame is displayed. It is not the same as one frame period (20 ms at 50 FPS).
Even a perfect pipeline has a floor: about 23 ms to read the frame out of the sensor, process it in the
ISP and copy it, about 11.5 ms of NPU hardware time, and a few ms of pre-processing, post-processing and
drawing. The realistic floor is therefore about 35 to 45 ms.

A change counts as significant only if it improves the metric by at least 10% and the difference is
more than twice the larger standard deviation across repeats. At least 25% counts as strong.

## 3. Phase 1: reference numbers

| Measurement | Result |
|---|---|
| Vendor benchmark (Hailo Model Zoo, Intel i5 PC, PCIe Gen3 x4) | 157 FPS |
| NPU alone on our Pi 5 (`hailortcli benchmark`, PCIe Gen3 x1) | 77.9 FPS, 11.46 ms hardware latency |
| Camera ceiling, 640x480 / 1296x972 / 1920x1080 | 67.5 / 50.0 / 35.4 FPS |
| CPU only, best (4 threads), PyTorch / NCNN | 3.58 / 12.87 FPS |

**What the camera ceiling means.** It is the number of frames per second the camera delivered to our
Python program in a loop that only captures and copies frames, with no inference and no drawing. It
depends on the exposure setting: with auto exposure (33 ms in this room) every mode would drop to 30 FPS.

**The camera runs 8% faster than listed.** In every mode the OV5647 delivered frames 8% faster than the
frame duration libcamera reports (50.0 FPS instead of 46.3 at 1296x972). This is why the ceiling is
measured rather than read from the mode list.

**All OV5647 sensor modes.** Listed FPS is what libcamera reports; measured FPS is the Phase 1D ceiling
with our fixed 15 ms exposure.

| Sensor mode | Field of view | Listed FPS | Measured FPS |
|---|---|---|---|
| 640x480 | near full, 4x4 binned/skipped | 62.5 | 67.5 |
| 1296x972 (used for all live results) | full, 2x2 binned | 46.3 | 50.0 |
| 1920x1080 | cropped centre, no binning | 32.8 | 35.4 |
| 2592x1944 | full, full resolution | 15.6 | not measured |

**Why 1296x972 was chosen.** It keeps the sensor's full field of view (2x2 binning), and its 50 FPS ceiling
leaves room above the baseline (about 36 FPS) for the optimizations to show. At 640x480 the NPU itself
would be close to the limit; 1920x1080 is cropped and its ceiling (35.4 FPS) is already near the baseline.

**What the CPU sweep means.** No camera is involved: the model runs on two fixed images from disk
(`bus.jpg`, `zidane.jpg`), so it measures the model's speed on the CPU alone. Speed peaks at 4 threads,
which is the number of cores, and falls at 6 and 8 threads for both backends. On the CPU the model itself
is the bottleneck: even NCNN's 12.9 FPS is far below the camera's 50 FPS, and a live CPU pipeline would be
slower still because the same cores would also capture and draw. The NPU alone is 6 times faster than the
best CPU runtime and 22 times faster than PyTorch. The sweep was the guaranteed fallback for Fig 3
(Level D); it can still be shown as a side panel.

**Why both PyTorch and NCNN.** The protocol asked for PyTorch, to check the May 2026 report (about 2.5 FPS
by default, about 4 at best, gains stopping near 4 threads). We confirmed the shape; the best was 3.58 FPS,
about 10% below that report. PyTorch is not what anyone would deploy on a Pi CPU, so NCNN was added as the
fair best-CPU number.

## 4. Why our Pi reaches half of the vendor number

Phase 1 alone could not say why the NPU gives 77.9 FPS on the Pi against 157 FPS in Hailo's table. The
vendor's host differs in several ways (PCIe x4 instead of x1, an Intel PC, other driver versions). We
tested the PCIe link directly by forcing it to Gen2, which halves its bandwidth:

| PCIe link | NPU alone | Hardware latency |
|---|---|---|
| Gen3 x1 (normal) | 77.9 FPS | 11.5 ms |
| Gen2 x1 (half the bandwidth) | 45.4 FPS | 19.8 ms |

Halving the link cut throughput by 42%, so most of each frame's NPU time depends on the link. The reason is
that YOLOv11n does not fit on the Hailo-8L in one piece: it is split into 5 contexts, and the weights for
each context are reloaded over PCIe every frame. A two-point fit puts about 74% of the per-frame time on
the link; scaled to an x4 link it predicts roughly 174 FPS, close to the vendor's 157. The poster can say
"limited by the Pi's PCIe x1 link (tested)"; the x4 prediction is an estimate.

## 5. Phase 2: the baseline and where its time goes

The baseline (B0) is a single loop: capture a frame, resize it on the CPU, run the NPU, post-process, draw
and display, then capture the next frame.

Results: 36.0 FPS (72% of the camera ceiling), latency 64.7 ms mean and 74.9 ms p99. Every displayed frame
is a distinct camera frame, but 28% of camera frames are never processed. Repeats agree within 0.23%,
and the per-stage timestamps add only 0.1 ms.

Mean time per frame by stage (ms):

| Stage | Time |
|---|---|
| Sensor readout + ISP + copy (floor, from the capture-only loop) | 23.3 |
| Frame waiting for the busy loop | 16.8 |
| Pre-processing (resize, pad, colour order) | 2.3 |
| Queue to NPU | 0.5 |
| NPU (11.5 ms hardware + about 3.4 ms host and Python overhead) | 14.9 |
| Post-processing | 0.35 |
| Draw + display | 6.7 |

The NPU is the slowest processing stage, but it is not the real problem. The loop does 24.7 ms of work in
sequence while a new frame arrives every 20 ms, so it cannot keep up and the NPU sits idle about half the
time. The largest avoidable cost is the 16.8 ms a ready frame waits for the loop to come back to it.
This set the order of the optimizations: O2 first, then O4, O1 and O3.

Two early guesses were corrected along the way. Frames do not pile up in the camera's buffers, because
Picamera2 always hands over the newest completed frame. The first estimate of the capture floor
(30.5 ms, taken from the baseline's fastest frames) was too high; the capture-only loop gives 23.3 ms.

## 6. Does the scene or the lighting matter?

**Person in the scene.** The issue is anything that changes between runs, not the person as such. A static
scene gives the same input in every run, so differences come only from the pipeline. A printed photo of a
person is fine; a real person moving in and out of view is not.

**Accuracy.** The study is about inference performance, not model accuracy. Detections per frame and top
confidence are still recorded, only as a sanity note: they would reveal a pipeline change that alters
what the model sees (for example a resize that crops or stretches the image). They are no longer a
pass/fail gate.

**Lighting.** Some smoke tests ran with the room lights off, and detections dropped from about 5 to below
1 per frame. Exposure is fixed, so the camera's timing does not depend on light; only the number of boxes
changes. In the baseline data each extra box adds about 0.06 ms of drawing, while the NPU (14.85 to 14.87 ms)
and post-processing (0.35 ms) stay flat. Lights off against lights on is about 0.3 ms, well below the
effects tested. None of the official data was affected: Phase 1 and the Gen2 test do not use the scene,
and Phase 2 ran with the lights on. All later batches ran with the lights on and repeated the baseline
inside the same session.

## 7. Does inference time depend on the number of objects?

For the neural network, no. The input is always 640x640 and the same layers run every time, which is why
the NPU stage stayed at 14.86 ms whether there were 3 or 7 boxes. Two later steps can depend on the scene.
Non-maximum suppression (NMS, which removes duplicate overlapping boxes) costs more when more candidate
boxes pass the score threshold; in our pipeline it is part of the compiled Hailo model and stayed at
0.35 ms, but our office scene is simple and a crowd was not tested. Drawing grows with the number of boxes
(about 0.06 ms per box), but that is the application, not inference.

Some detectors remove NMS so that the output step costs the same every frame: the DETR family (for example
RT-DETR), which always predicts a fixed set of slots; YOLOv10, which is trained to give one prediction per
object and takes a fixed top-k; and YOLO26 from Ultralytics. Any of them would first need to compile for
the Hailo-8L, and transformer layers are often only partly supported on small NPUs. With NMS, the cost can
still be bounded by capping candidates and outputs, which is what real-time systems need: a known worst
case rather than a constant average. In this study the effect is under 1% of latency, so it belongs in the
limitations, not in a change of model.

## 8. Phase 3: the four optimizations

Each change was added on top of the best configuration so far and tested against the step before it.

**O1, resize in the camera ISP.** In the baseline the camera hands over the full 1296x972 frame and the CPU
shrinks it. With O1 the Pi 5's image signal processor, which already processes every frame, uses its
hardware scaler to output 640x480 directly. No extra library is involved: it is the `main` stream size in
the Picamera2 configuration (`scripts/pipeline.py`, around line 206), while the `sensor` setting keeps the
sensor mode at 1296x972, so field of view, frame rate and exposure are unchanged. The CPU only pads.

**O2, pipelined threads.** Three threads work at the same time, like an assembly line, connected by small
queues: capture and pre-processing; NPU; post-processing, drawing and display.

**O3, asynchronous NPU calls.** The program submits a frame to the NPU and continues without waiting, so up
to 2 frames can be inside the NPU at once.

**O4, newest frame only.** A one-frame slot between capture and the NPU is overwritten by each new frame, so
the NPU never works on an old one; the camera also gets fewer buffers.

**Sensor mode and ISP output size are separate settings.** The sensor mode (only four fixed choices on the
OV5647) sets how the sensor reads out the image, and with it the field of view, frame rate and capture
time. The ISP output size can be almost any size. The model needs 640x640, but the camera image is 4:3, so
squeezing it straight to 640x640 would stretch objects. Both the baseline and O1 therefore shrink to 640x480
and add 80 grey rows above and below (letterboxing, the same as in YOLO training). The only difference is
who does the shrinking:

| | Sensor mode | ISP output | Shrink to 640x480 done by | CPU then does |
|---|---|---|---|---|
| Baseline and O2 | 1296x972 | 1296x972 | CPU (OpenCV) | pad to 640x640, colour order |
| O1 (final) | 1296x972 | 640x480 | ISP hardware | pad to 640x640, colour order |

Choosing the 640x480 sensor mode instead would be a different experiment (different field of view, about
67 FPS and a shorter capture time).

## 9. Phase 3 results and decisions

All runs from one session (2026-12-11 23:48 to 2026-12-12 00:29), lights on, 23 of 23 runs valid.

| Pipeline | FPS | Latency mean (ms) | Latency p99 (ms) |
|---|---|---|---|
| Baseline | 36.1 | 64.5 | 74.6 |
| + O2 threads | 50.0 | 53.1 | 56.2 |
| + O2 + O4 newest frame | 50.0 | 52.6 | 55.2 |
| + O2 + O1 ISP resize | 50.0 | 45.0 | 47.3 |
| + O2 + O1 + O3 async NPU | 50.0 | 44.9 | 47.1 |
| + O2 + O4 + O1 + O3 | 50.0 | 44.8 | 46.9 |

O2 was kept: FPS rose 38.5% to the camera ceiling, mean latency fell 18% and p99 fell 25%. Every camera
frame is now processed.

O1 was kept: mean and p99 latency fell by about 15%, with or without O4. It saved more than the 1.8 ms of
CPU resize because the smaller frame is also cheaper to copy and to draw (draw and display fell from 8.4 to
4.6 ms in the smoke test), and the threads share the CPU, so lighter work in one speeds up the others.
One trade-off to mention: the optimized pipeline displays a 640x480 image instead of 1296x972.

O4 was reverted: under 1% change, not significant. Once O2 keeps up with the camera, no old frames queue up
for it to skip.

O3 was reverted: 0.3% change, not significant. A frame arrives every 20 ms and the NPU needs about 15 ms,
so a second frame in flight never has anything to overlap with.

The final pipeline is the baseline plus O2 and O1. Two changes were significant, so Fig 3 uses fallback
Level A (the staircase). FPS is at the camera ceiling, so only a faster camera mode could raise it.
Latency (45 ms) is about the sum of one frame's stages (23 ms capture, 15 ms NPU, about 6 ms for the rest),
so no waiting is left; going lower would need a smaller sensor mode or less work per frame. Within-run
latency jitter fell from about 5.9 ms to about 1 ms. A small remaining CPU step, the BGR to RGB colour
swap (about 0.5 ms), could be removed by requesting a different pixel format; it is below the 10% threshold
and was not tested.

## 10. Final confirmation run and figures

The final batch runs the baseline and the final pipeline alternately, 5 times each, plus the final pipeline
3 times with per-stage timing. These are the numbers the poster quotes. It ran on 2026-12-12 (01:09 to
01:28), 13 of 13 runs valid, lights on.

| | Baseline | Optimized (B0 + O2 + O1) | Change |
|---|---|---|---|
| FPS | 36.1 | 50.0 | +38.6% |
| Latency mean (ms) | 64.5 | 45.0 | −30.2% |
| Latency p99 (ms) | 74.7 | 47.3 | −36.7% |
| Within-run latency sd (ms) | 5.95 | 1.08 | |
| Camera frames skipped | 27.8% | 0% | |

All three main changes are strong, and the numbers match the Phase 3 session within 0.1 ms. In the
optimized pipeline the frame-waiting time fell from 16.8 to 0.2 ms, pre-processing from 2.3 to 0.9 ms and
draw + display from 6.7 to 4.5 ms; the NPU stays at 14.9 ms and is now busy 75% of the time instead of 53%.
What remains is almost entirely the camera's readout (23.3 ms) and the NPU itself.

One caveat for Fig 2: the readout floor (23.3 ms) was measured with full-size 1296x972 output. The
optimized pipeline outputs 640x480, so its true floor may be a little lower and its waiting time a little
higher, but the wait is under about 1 ms either way.

| Figure | Content | Data |
|---|---|---|
| Fig 1, the gap | Vendor 157, NPU alone 78, live baseline 36, live optimized 50 FPS; camera ceiling dashed | Phase 1 and final run |
| Fig 2, where the time goes | Time per frame by stage, baseline and optimized | Phase 2 and final run |
| Fig 3, the staircase | Baseline, + threads (O2), + ISP resize (O1): FPS, and latency mean with p99 | Phase 3 session |
| Fig 3-D (optional side panel) | CPU-only FPS and latency against thread count, PyTorch and NCNN | Phase 1 |

Fig 3 caption should state that O4 and O3 were tested and reverted (no significant effect).

**Why the same quantity shows slightly different values.** Baseline mean latency is 64.5 ms in the final
run (headline numbers and Fig 1), 64.4 ms in Fig 3 (all steps from the Phase 3 session) and 64.8 ms in
Fig 2 (per-stage timing runs, whose stage times add up to 64.8 ms). These are separate runs of the same
configuration and agree within 0.4 ms.

**Figure versions tried.** The figures went through three versions on 2026-12-12:

| Version | Commit | What changed | Outcome |
|---|---|---|---|
| First drafts | `900c101` | 18 pt text at 33 cm width; labels overlapped and were hard to match to bars | replaced |
| Restyle | `8ac87f4` | 10 to 12 pt at 24 cm width; Fig 1 values beside each bar; Fig 2 one colour per stage with a legend, small stages listed under their bar, frame waiting hatched; Fig 3 mean and p99 as side-by-side bars | **kept (current)** |
| Print-size spec | `a6aea03` | Fixed print sizes with all text at 22 pt; blue = optimized and grey = baseline in every figure; Fig 2 with frame waiting in orange and pre, queue and post merged into "Other CPU"; Fig 3 with mean bars and black p99 ticks; every number from the final run | reverted in `51dd5ff` |

The user found the restyled figures (`8ac87f4`) clearer than the print-size version, so those are the poster
figures. The print-size version stays in the git history if it is needed later. With the restyled figures,
each figure keeps its own data source (Fig 1 final run, Fig 2 per-stage runs, Fig 3 Phase 3 session), and
the captions in `RESULTS.md` say so.

## 11. Questions to expect at the poster

*Why not just use the vendor's number?* It was measured on a PC with a PCIe x4 link and no camera. On the
Pi the x1 link halves NPU throughput (tested with Gen2), and the live pipeline adds capture, drawing and
the order of work.

*Is the NPU the bottleneck?* No. On its own it runs at 77.9 FPS, faster than the camera. In the baseline
it was idle about half the time.

*What gave the biggest gain?* Running the stages in parallel threads (O2), which took FPS to the camera
ceiling.

*Why did async NPU calls not help?* With frames 20 ms apart and the NPU needing 15 ms, there is never a
second frame to overlap.

*Could it go faster?* Not in FPS with this camera mode, since 50 FPS is the camera's ceiling. Latency could
fall with a smaller sensor mode or less per-frame work. A PCIe x4 host would raise NPU-only throughput.

*Does the number of objects change the timing?* Only through drawing, about 0.06 ms per box; the NPU time
is constant.

*Limitations.* One model (YOLOv11n), one camera (OV5647), one fixed office scene, Python pipeline, ambient
temperature not recorded, runs shortened to 5 s warm-up plus 20 s measured (user decision).

## 12. Repository and attribution

The study is in the public GitHub repository `sameer302/deployment-of-ai-ml-models-on-edge-devices`
(folder `bottleneck_analysis/pi5_poster_pipeline/`), including scripts, raw data, figures and these notes.
The repository was renamed to lower case on GitHub, and the local remote URL was updated to match.

Every commit is authored by the user. Commits made with Claude Code's help end with a
`Co-Authored-By: Claude` line, which is why GitHub lists Claude as a contributor. Two options were
considered: stop adding the line, or also remove it from the 11 earlier commits by rewriting history and
force-pushing. The user decided (2026-12-12) to keep Claude as co-author, so the line stays on new
commits and the history is unchanged.

The Phase 0 sanity frame (`figures/sanity_frame.jpg`) shows an identifiable person, so it is kept on the
Pi only and listed in `.gitignore` (documented in `figures/README.md`).
