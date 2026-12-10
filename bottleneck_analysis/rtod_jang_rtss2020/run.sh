#!/usr/bin/env bash
# Start infer.py with the shared venv_vision and the desktop display. All arguments go to infer.py.
#   bash run.sh                      # defaults (Picamera2 video config, 640x480 @ 30 fps)
#   bash run.sh --on-demand          # R-TOD on-demand capture
#   CORES=1-3 bash run.sh            # optional: pin to cores 1-3 (e.g. leave core 0 to the profiler)
# Usable as the workload script for the performance-analysis profiler (GUIDE.md A4).
set -e
cd "$(dirname "$0")"
REPO="$(cd ../.. && pwd)"

export DISPLAY="${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"

source "$REPO/venv_vision/bin/activate"

if [ -n "$CORES" ]; then
    exec taskset -c "$CORES" python3 infer.py "$@"
fi
exec python3 infer.py "$@"
