# figures

Poster figures, each as PDF (vector) and PNG (300 dpi, Fig 1-3 at print size with 22 pt text), drawn by `../scripts/plots.py` from
`../data/summary.csv` and the raw run files (`python3 ../scripts/plots.py` redraws all of them).

| File | Content |
|---|---|
| `fig1_gap` | Vendor 157, NPU alone 78, live baseline 36, live optimized 50 FPS; camera ceiling dashed |
| `fig2_stages` | Time per frame by stage, baseline against optimized; numbers in `fig2_stage_table.csv` |
| `fig3_staircase` | Baseline, + threads (O2), + ISP resize (O1): FPS, and latency mean with p99 |
| `fig3D_cpu_thread_sweep` | CPU-only FPS and latency against thread count, PyTorch and NCNN |

## Not on GitHub

`sanity_frame.jpg` exists in this folder on the Pi but is listed in the repository's `.gitignore`. It is the
Phase 0 camera frame with detection boxes drawn (`pipeline.py --save-frame`), used to check that the boxes
land on the right objects. It shows an identifiable person and the repository is public, so it stays local
(user decision, 2026-12-12). To make a new one, run `pipeline.py` with `--save-frame <path>.jpg` on a scene
without people (see `../LOG.md`, Phase 0).
