# Bottleneck analysis

Reproducing results from papers on where time goes in edge inference pipelines (camera capture, buffering,
preprocessing, inference, postprocessing, display), on the Raspberry Pi 5. One folder per paper.

Experiments use the shared `venv_vision` and models from `aiml_models/` at the repo root. Platform metrics are
recorded with the separate `performance-analysis` repo (`setup.py` for the pre-run check, then `measure.py`).

| Folder | Paper | Question | Status |
|---|---|---|---|
| `rtod_jang_rtss2020/` | Jang et al., "R-TOD: Real-Time Object Detector with Minimized End-to-End Delay for Autonomous Driving", IEEE RTSS 2020 | How much of camera-to-display latency is frames waiting in the capture buffer, and does capturing on demand remove it? | in progress (Fig. 1 done, hand tests) |
| `pi5_poster_pipeline/` | Own study (poster), protocol in `PROTOCOL.md` | Same YOLOv11n HEF on the Hailo-8L: how far is the live camera pipeline from the chip's own speed, which stage sets the pace, and which pipeline changes close the gap? | done: 36 → 50 FPS, 64.5 → 45.0 ms (see `RESULTS.md`) |
