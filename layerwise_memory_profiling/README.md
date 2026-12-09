# Layer-wise memory profiling

Per-layer memory (weights, activations, runtime buffers) and latency of models running on the Raspberry Pi 5.

| Folder | Model | Status |
|---|---|---|
| [`segmentation/`](segmentation/) | FCN-8s ResNet-18, semantic segmentation (Cityscapes), ONNX Runtime | in progress; plan in `segmentation/plan/` |

Scripts are run from the repo root with the shared venvs, for example:

```bash
venv_cpu/bin/python layerwise_memory_profiling/segmentation/semantic/01_fcn/fcn8_resnet18/run_eval.py --num-images 500 --threads 4
```

The scripts find their datasets relative to their own location
(`layerwise_memory_profiling/segmentation/datasets/`), so they work from any working directory.
