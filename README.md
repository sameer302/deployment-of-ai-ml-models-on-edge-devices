# Deployment-of-AI-ML-Models-on-Edge-Devices

AI/ML work on the Raspberry Pi 5, in three sections that share one model store and a few Python environments.

| Folder | What it is |
|---|---|
| [`layerwise_memory_profiling/`](layerwise_memory_profiling/) | Layer-by-layer memory and latency profiling of models on the Pi 5. First model: FCN-8s ResNet-18 semantic segmentation (`segmentation/`). |
| [`bottleneck_analysis/`](bottleneck_analysis/) | Reproducing findings from papers on where time goes in edge inference pipelines, one folder per paper. First: R-TOD (Jang et al., RTSS 2020). |
| [`deployment_trials/`](deployment_trials/) | Trying which models run on which accelerator / runtime on the Pi 5. The goal is "does it deploy, and how", not careful benchmarking. |
| [`figures/`](figures/) | All graphs made from our measurements, one subfolder per project. |
| `lecture/` | Lecture material: backend comparison (PyTorch / ONNX Runtime / NCNN / Hailo) and live-camera demos. Not committed yet. |

Platform-level profiling (CPU, memory, thermal, power, accelerator monitoring) lives in the separate
[`performance-analysis`](https://github.com/sameer302/Performance-Profiling-for-Edge-Devices) repo. Use it from there; don't copy a profiler into this repo.

## Shared resources (repo root)

### `aiml_models/`
Model files used by all three sections.
- Split into `pre-built_models/` (available online) and `custom_models/` (trained or modified by me or my lab).
- Then by domain (e.g. `vision/`), task (e.g. `object_detection/`) and the processor it runs on (`cpu/`, `hailo8_npu/`, `hailo8l_npu/`).
- One processor folder can hold several formats of the same model (e.g. `.pt`, `.onnx`, NCNN).

### Python environments
Venvs are kept at the repo root and shared, so the same libraries are not downloaded once per folder.
Each venv holds its own `.gitignore`, so it never ends up in git. Rebuild one from its requirements file (the rebuild command is at the top of each file).

| Venv | Contents | Used by | Requirements |
|---|---|---|---|
| `venv_cpu` | ONNX Runtime, OpenCV, no PyTorch | segmentation measurements (kept free of torch on purpose), lecture ONNX runs | `requirements_cpu.txt` |
| `venv_torch` | PyTorch (CPU build), ONNX Runtime, OpenCV | `onnx_to_pytorch.py` | `requirements_torch.txt` |
| `venv_vision` | Ultralytics, PyTorch, ncnn, OpenCV + the apt Picamera2 (`--system-site-packages`) | deployment trials, bottleneck analysis, lecture PyTorch/NCNN runs | `requirements_vision.txt` |

`venv_vision` is the former `deployment_pipelines/.../ncnn_ultralytics/venv`. Its torch build carries about 4 GB of CUDA libraries the Pi cannot use; rebuilding it CPU-only is a pending clean-up.

## Future tasks
- Rebuild `venv_vision` with a CPU-only torch.
- Add relative paths everywhere (done for the deployment-trial run scripts).
- Add a setup / environment note to every deployment trial: exact hardware, its specifications and operating mode.
- More system baseline settings and performance metrics; thermal and power analysis; CPU-core pinning; reproducibility scoring
  (most of this belongs in the `performance-analysis` repo).
