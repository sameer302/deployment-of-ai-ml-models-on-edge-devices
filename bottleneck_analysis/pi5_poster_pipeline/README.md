# Pi 5 live-pipeline experiments for the poster

End-to-end pipeline optimization on a Raspberry Pi 5 + Hailo-8L: same YOLOv11n HEF, only the pipeline
around the model changes. Produces three poster figures (the gap, where the time goes, before vs. after).

- `PROTOCOL.md`: the full experiment protocol (phases, gates, measurement rules). Read this first.
- `LOG.md`: running log of every gate, number and decision.
- `DISCUSSION_NOTES.md`: the questions raised during the study and their answers, in plain words, for
  recording results and explaining them at the poster (includes expected audience questions).
- `env/environment.md`: hardware and software record (+ `pip_freeze_venv_vision.txt`).
- `scripts/`: `pipeline.py` (one script, variants by flags), `camera_ceiling.py`, `cpu_thread_sweep.py`,
  `run_batch.sh` (official runs, user runs it in a clean terminal), `analyze.py`, `plots.py`.
- `data/raw/<phase>/<variant>/run_<k>.csv`: per-frame raw data, never overwritten. `data/smoke/` holds
  smoke-test output, never used in figures.
- `figures/`, `RESULTS.md`: final figures and the placeholder-to-value table.

Shared resources (no copies): model
`aiml_models/pre-built_models/vision/object_detection/hailo8l_npu/yolov11n.hef` (and `cpu/yolo11n.pt` for the
CPU sweep), Python env `venv_vision` at the repo root.

## Running official batches

Exit Claude Code and close other work, then from the repo root:

```
bash bottleneck_analysis/pi5_poster_pipeline/scripts/run_batch.sh <phase>
```
