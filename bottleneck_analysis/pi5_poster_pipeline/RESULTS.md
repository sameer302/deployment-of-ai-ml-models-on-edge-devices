# Results: Pi 5 + Hailo-8L live YOLOv11n pipeline

Numbers for the poster, each with its source. Values are means over repeats, with the standard deviation
across repeats where given. Run details and every decision are in `LOG.md`; explanations in plain words
are in `DISCUSSION_NOTES.md`. Per-run data: `data/runs.csv`; per-variant summary: `data/summary.csv`.

## Poster placeholders

| Placeholder | Value | Source |
|---|---|---|
| Vendor benchmark FPS | 157 FPS (Hailo Model Zoo, HAILO8L yolov11n, batch 1, Intel i5-9400 host, PCIe Gen3 x4) | 1A, `LOG.md` |
| NPU alone on our board, FPS | 77.9 ± 0.0 FPS (hardware latency 11.46 ms), PCIe Gen3 x1 | 1B, `data/raw/phase1/1B_npu_only/` |
| Live pipeline FPS (B0) | 36.0 ± 0.1 FPS (Phase 2); 36.1 ± 0.04 FPS in the final run | Phase 2 light pass, `data/raw/phase2/B0_light/` |
| Slowest stage (B0) | NPU inference, 14.9 ms of 64.8 ms (11.5 ms hardware + 3.4 ms host overhead); largest avoidable cost is 16.8 ms of frame waiting | Phase 2 heavy pass, `figures/fig2_stage_table.csv` |
| FPS before → after | 36.1 ± 0.04 → 50.0 ± 0.004 FPS (+38.6%) | Final run, `data/raw/final/` |
| Mean latency before → after (ms) | 64.5 ± 0.15 → 45.0 ± 0.19 ms (−30.2%) | Final run |
| p99 latency before → after (ms) | 74.7 ± 0.22 → 47.3 ± 0.14 ms (−36.7%) | Final run |
| Profiler overhead (ms) | 0.1 ms (B0, heavy vs light); not measurable for the final pipeline (heavy 44.8 vs light 45.0 ms) | Phase 2 and final run |
| Fallback level used | A (two significant changes: O2 and O1) | Gate 3, `LOG.md` |

All three before → after changes are strong by the study's rule (at least 25% better and a difference
more than twice the larger standard deviation). Within-run latency jitter fell from 5.95 to 1.08 ms.
The final pipeline processes every camera frame (0% skipped, against 27.8% in the baseline).

## Supporting numbers

| Quantity | Value | Source |
|---|---|---|
| Camera ceiling, 640x480 / 1296x972 / 1920x1080 | 67.5 / 50.0 / 35.4 FPS | 1D |
| Capture floor (readout + ISP + copy) at 1296x972 | 23.3 ms | 1D |
| CPU only, best (4 threads), PyTorch / NCNN | 3.58 / 12.87 FPS | 1C |
| NPU alone with PCIe Gen2 x1 | 45.4 FPS (−42% against Gen3), hardware latency 19.8 ms | extra test, `data/raw/pcie_gen2/` |

Stage times per frame, mean ms (heavy pass, 3 repeats each):

| Stage | Baseline | Optimized |
|---|---|---|
| Readout + ISP + copy (floor) | 23.3 | 23.3 |
| Frame waiting | 16.8 | 0.2 |
| Pre-processing | 2.3 | 0.9 |
| Queue to NPU | 0.5 | 0.6 |
| NPU | 14.9 | 14.9 |
| Post-processing | 0.4 | 0.5 |
| Draw + display | 6.7 | 4.5 |
| Total | 64.8 | 44.8 |

NPU busy fraction rose from 0.53 to 0.75.

## Figures (`figures/`, PDF and PNG at 300 dpi)

| File | Content |
|---|---|
| `fig1_gap` | Vendor 157, NPU alone 78, live baseline 36, live optimized 50 FPS; camera ceiling 50 FPS dashed |
| `fig2_stages` | Time per frame by stage, baseline against optimized (table: `fig2_stage_table.csv`) |
| `fig3_staircase` | Baseline, + threads (O2), + ISP resize (O1): FPS, and latency mean with p99 (final run; O2 step from Phase 3) |
| `fig3D_cpu_thread_sweep` | Optional side panel: CPU-only FPS and latency against thread count, PyTorch and NCNN |

Suggested caption note for Fig 3: O4 (newest frame only) and O3 (asynchronous NPU calls) were tested and
reverted, with no significant effect.

## In plain words

**Camera mode.** 1296x972 (2x2 binned, full field of view). Its measured ceiling of 50 FPS leaves room
above the baseline for changes to show; 640x480 would bring the NPU close to the limit, and 1920x1080 is
cropped with a ceiling near the baseline. Exposure was fixed at 15 ms, gain 6.5, so the frame rate does not
depend on room light.

**Sink.** HDMI monitor, through an OpenCV window, in every live run.

**Kept and reverted.** O2 (pipelined threads) was kept: it took FPS to the camera ceiling. O1 (resize in the
camera's ISP) was kept: it cut latency by about 15% by removing the CPU resize and making the frame cheaper
to copy and draw. O4 was reverted because once O2 keeps up with the camera, no old frames queue up. O3 was
reverted because frames arrive every 20 ms and the NPU needs 15 ms, so a second frame in flight has nothing
to overlap with. The protocol's order (O1, O2, O3, O4) was changed to O2, O4, O1, O3 from the Gate 2 data.

**Surprises.**
- The NPU alone reaches only half the vendor's number. Forcing the PCIe link to Gen2 cut it by 42%, so the
  Pi's x1 link is the main limit: the model is split into 5 contexts and its weights cross the link every
  frame.
- The OV5647 delivers frames 8% faster than libcamera's listed frame duration, in every mode.
- In the baseline the NPU was the slowest stage but sat idle about half the time; the loop order, not the
  NPU, set the speed.
- After optimization latency is 45 ms, close to the sum of one frame's stages, so the remaining cost is the
  camera's readout and the NPU itself.

**Deviations from the protocol (user decisions, logged).** Runs shortened to 5 s warm-up plus 20 s measured;
accuracy recorded as a sanity note only, not a gate; ambient temperature not recorded; PCIe Gen2 test added.
The optimized pipeline displays a 640x480 image instead of 1296x972.

## Caption material for the figures

Common setup (any caption or the methods box): Raspberry Pi 5 (16 GB), Hailo-8L on PCIe Gen3 x1,
YOLOv11n HEF (batch 1, 640x640 input), OV5647 camera in 1296x972 sensor mode (full field of view, 2x2
binned, measured 50.0 FPS), exposure fixed at 15 ms, output on an HDMI monitor. Each bar or point is the
mean of 3 to 5 runs (5 s warm-up + 20 s measured); error bars are sd across runs. Latency is measured from
the sensor timestamp to the frame being displayed.

Colour code in all three figures: blue = optimized pipeline, grey = baseline or reference. In Fig 2,
orange marks frame waiting, the cost the optimization removed.

- **Fig 1.** Throughput of YOLOv11n on the Hailo-8L. Vendor value from the Hailo Model Zoo (Intel i5 PC host,
  PCIe Gen3 x4, no camera). NPU alone: `hailortcli benchmark` on the Pi 5 (x1 link; 45.4 FPS when the link
  is forced to Gen2). Live pipeline: camera to display. Percentages: change from the bar above.
  Dashed line: measured camera ceiling, 50 FPS.
- **Fig 2.** Mean time per frame by stage. Readout + ISP (23.3 ms) is the camera's minimum (sensor readout,
  ISP and copy), measured in a capture-only loop. Frame waiting is time a ready frame waits for the
  pipeline: 16.8 ms in the baseline, 0.2 ms after optimization. Other CPU = pre-processing + queue to NPU +
  post-processing. NPU = 11.5 ms hardware + host overhead. Display = drawing boxes and showing the frame.
  Optimized pipeline: pipelined threads + ISP resize (ISP output 640x480). Values come from the per-stage
  timing runs, so the totals (64.8 and 44.8 ms) differ from the latency in Fig 3 (64.5 and 45.0 ms) by up to
  0.3 ms: same configurations, different runs.
- **Fig 3.** Effect of each kept change, added in turn. O2: capture, NPU and display in separate threads.
  O1: resize in the camera ISP instead of the CPU. Bars: mean latency; black ticks: p99. Percentages: change
  against the baseline. O4 (newest frame only) and O3 (asynchronous NPU calls) were tested and reverted
  (under 1% change). Baseline and final from the final confirmation run; the O2 step from the Phase 3
  session (the only run of O2 alone).
- **Fig 3-D (optional).** YOLOv11n on the Pi 5 CPU only, fixed images (no camera), against thread count.
  Best: NCNN 12.9 FPS, PyTorch 3.6 FPS, both at 4 threads (the core count).

## Number consistency

Every number comes from `data/summary.csv`. FPS and latency for baseline and optimized (Fig 1, Fig 3, the
headline numbers 36.1 → 50.0 FPS, 64.5 → 45.0 ms mean, 74.7 → 47.3 ms p99) are from the final confirmation
run. Fig 2's stage times are from the per-stage timing runs (B0_heavy in Phase 2, FINAL_heavy in the final
run), whose totals are 64.8 and 44.8 ms; the caption says so.

