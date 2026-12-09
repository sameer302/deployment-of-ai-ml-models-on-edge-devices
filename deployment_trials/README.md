# Deployment trials

Which models run on which accelerator and runtime on the Raspberry Pi 5, and what it takes to get them running.
The aim is to find out whether and how something deploys, not to benchmark it carefully (that belongs in
`bottleneck_analysis/` or `layerwise_memory_profiling/`).

Layout: `<processor>/<host device>/<runtime>/`. Each trial folder holds its inference script, a run script
(`rasp_pi_5_*.sh`, runnable from anywhere), a `requirements.txt` and its results.
All trials use the shared `venv_vision` and models from `aiml_models/` at the repo root.

| Model | Processor | Runtime | Folder | Works? | Notes |
|---|---|---|---|---|---|
| YOLO11n (NCNN) | CPU | ncnn, own pre/post-processing | [`cpu/raspberry_pi_5/ncnn/`](cpu/raspberry_pi_5/ncnn/) | yes | no Ultralytics needed at run time |
| YOLO11n (NCNN) | CPU | Ultralytics | [`cpu/raspberry_pi_5/ncnn_ultralytics/`](cpu/raspberry_pi_5/ncnn_ultralytics/) | yes | |
| YOLO11n (HEF) | Hailo-8 / Hailo-8L NPU | HailoRT | see `lecture/bench/` for now | yes | a HEF only runs on the chip it was compiled for |

Hardware used (Pi 5, camera, power supply, display): see [`cpu/raspberry_pi_5/readme.md`](cpu/raspberry_pi_5/readme.md).

Run a trial:

```bash
bash deployment_trials/cpu/raspberry_pi_5/ncnn/rasp_pi_5_ncnn.sh
bash deployment_trials/cpu/raspberry_pi_5/ncnn_ultralytics/rasp_pi_5_ncnn_ultralytics.sh
```
