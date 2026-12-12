#!/usr/bin/env bash
# Official measurement batches (PROTOCOL.md §2.1, HANDOFF). Run with Claude Code CLOSED, in a fresh terminal,
# with nothing else working on the Pi (no browser, no other jobs). From anywhere:
#
#   bash bottleneck_analysis/pi5_poster_pipeline/scripts/run_batch.sh phase1
#
# It asks for the sudo password once (CPU governor -> performance; restored to the previous governor at exit).
# Per run: wait until SoC temp is within 2 C of the batch's first-run start temp or below 50 C, run (WARMUP s
# warm-up + DURATION s measured inside each script, defaults 5 + 20), record get_throttled before/after. Raw data goes to
# data/raw/<phase>/<variant>/run_<k>.*, never overwritten; every run is listed in data/raw/<phase>/batch_log.csv.
# Repeats are interleaved (rep 1 of everything, then rep 2, ...) so slow drift does not favour one variant.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
STUDY="$(dirname "$HERE")"
REPO="$(cd "$STUDY/../.." && pwd)"
PY="$REPO/venv_vision/bin/python"
HEF="$REPO/aiml_models/pre-built_models/vision/object_detection/hailo8l_npu/yolov11n.hef"
PHASE="${1:?usage: run_batch.sh <phase1|...>}"
REPEATS="${REPEATS:-3}"
RAW="$STUDY/data/raw/$PHASE"
mkdir -p "$RAW"
BLOG="$RAW/batch_log.csv"
[ -f "$BLOG" ] || echo "time,variant,run,temp_before_c,throttled_before,throttled_after,exit_code,status" > "$BLOG"

export DISPLAY="${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"

# --- preflight --------------------------------------------------------------------------------------------
if pgrep -x claude >/dev/null; then
    echo "Claude Code is running (pgrep -x claude). Exit it first: official runs need a clean Pi."; exit 1
fi
for p in chromium chromium-browser firefox; do
    pgrep -x "$p" >/dev/null && { echo "$p is running: close it first."; exit 1; }
done

GOV_FILES=(/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor)
OLD_GOV="$(cat "${GOV_FILES[0]}")"
restore_gov() { for f in "${GOV_FILES[@]}"; do echo "$OLD_GOV" | sudo tee "$f" >/dev/null; done; echo "[batch] governor restored to $OLD_GOV"; }
for f in "${GOV_FILES[@]}"; do echo performance | sudo tee "$f" >/dev/null || { echo "could not set governor"; exit 1; }; done
trap restore_gov EXIT
if [ "$(sort -u "${GOV_FILES[@]}")" != "performance" ]; then echo "governor not performance on all cores"; exit 1; fi

STAMP="$(date +%Y%m%d_%H%M%S)"
{
    echo "batch $PHASE started $STAMP"
    echo "governor: $(sort -u "${GOV_FILES[@]}" | tr '\n' ' ')"
    echo "pcie: $(cat /sys/bus/pci/devices/0001:01:00.0/current_link_speed) x$(cat /sys/bus/pci/devices/0001:01:00.0/current_link_width)"
    echo "$(vcgencmd measure_temp) $(vcgencmd get_throttled) arm=$(vcgencmd measure_clock arm)"
    echo "hef sha256: $(sha256sum "$HEF" | cut -d' ' -f1)"
    echo "processes (top 15 by CPU):"; ps -eo pcpu,pmem,comm --sort=-pcpu | head -16
} > "$RAW/batch_${STAMP}_env.txt"
echo "[batch] $PHASE: environment snapshot in $RAW/batch_${STAMP}_env.txt"

# --- helpers ------------------------------------------------------------------------------------------------
temp_c() { vcgencmd measure_temp | sed -E "s/temp=([0-9.]+).*/\1/"; }
REF_TEMP=""
wait_temp() {
    local t; t="$(temp_c)"
    if [ -z "$REF_TEMP" ]; then REF_TEMP="$t"; echo "[batch] reference start temperature $REF_TEMP C"; return; fi
    while awk -v t="$t" -v r="$REF_TEMP" 'BEGIN{exit !((t > r + 2) && (t >= 50))}'; do
        echo "[batch]   cooling: $t C (need <= $(awk -v r="$REF_TEMP" 'BEGIN{print r+2}') C or < 50 C)"
        sleep 10; t="$(temp_c)"
    done
}
# run <variant> <command...>: the token @OUT@ in the command becomes data/raw/<phase>/<variant>/run_<k>
run() {
    local variant="$1"; shift
    local dir="$RAW/$variant"; mkdir -p "$dir"
    local k=1
    while [ -e "$dir/run_$k.csv" ] || [ -e "$dir/run_$k.json" ] || [ -e "$dir/run_$k.txt" ]; do k=$((k + 1)); done
    local out="$dir/run_$k" args=() x
    for x in "$@"; do args+=("${x//@OUT@/$out}"); done
    wait_temp
    local tb thb tha rc status
    tb="$(temp_c)"; thb="$(vcgencmd get_throttled | cut -d= -f2)"
    echo "[batch] $(date +%H:%M:%S) $variant run_$k (temp $tb C)"
    "${args[@]}"; rc=$?
    tha="$(vcgencmd get_throttled | cut -d= -f2)"
    status=ok
    [ "$rc" -ne 0 ] && status=failed
    [ "$tha" != "0x0" ] && status=throttled_discard
    [ "$status" != ok ] && echo "[batch]   WARNING: $variant run_$k status=$status (exit $rc, throttled $tha)"
    echo "$(date -Iseconds),$variant,$k,$tb,$thb,$tha,$rc,$status" >> "$BLOG"
}

# --- phases ---------------------------------------------------------------------------------------------------
# Shortened timings (user decision 2026-12-11, protocol said 10 s + 60 s): 5 s warm-up + 20 s measured.
WARMUP="${WARMUP:-5}"
DURATION="${DURATION:-20}"

phase1() {
    local rep b t m
    for rep in $(seq "$REPEATS"); do
        echo "[batch] ===== phase1 repeat $rep / $REPEATS ====="
        # 1B NPU only: hailortcli benchmark, batch 1, DURATION s per mode (hw_only, streaming, latency)
        run 1B_npu_only bash -c 'hailortcli benchmark -t "$3" --batch-size 1 --csv "$1.csv" "$2" > "$1.txt" 2>&1' _ @OUT@ "$HEF" "$DURATION"
        # 1D camera ceiling for the three candidate modes
        for m in 640x480 1296x972 1920x1080; do
            run "1D_ceiling_$m" "$PY" "$HERE/camera_ceiling.py" --mode "$m" --warmup "$WARMUP" --duration "$DURATION" --out @OUT@
        done
        # 1C CPU-only thread sweep, both backends
        for b in torch ncnn; do
            for t in 1 2 3 4 6 8; do
                run "1C_${b}_t$t" "$PY" "$HERE/cpu_thread_sweep.py" --backend "$b" --threads "$t" \
                    --warmup "$WARMUP" --duration "$DURATION" --out @OUT@
            done
        done
    done
}

# Camera mode chosen at Gate 1 (LOG.md): 1296x972, 2x2 binned, full FOV. Sink: HDMI display for every run.
MODE=1296x972
B0=(--mode "$MODE" --resize cpu --threads single --npu sync --sink display)

phase2() {
    # Baseline B0: heavy pass (per-stage timestamps, Fig 2) and light pass (FPS/latency, Fig 1 and 3)
    local rep
    for rep in $(seq "$REPEATS"); do
        echo "[batch] ===== phase2 repeat $rep / $REPEATS ====="
        run B0_heavy "$PY" "$HERE/pipeline.py" "${B0[@]}" --instrument heavy \
            --warmup "$WARMUP" --duration "$DURATION" --out @OUT@
        run B0_light "$PY" "$HERE/pipeline.py" "${B0[@]}" --instrument light \
            --warmup "$WARMUP" --duration "$DURATION" --out @OUT@
    done
}

# Phase 3 optimizations (order from Gate 2: O2 -> O4 -> O1 -> O3), each added on top of the previous one.
O2=(--mode "$MODE" --resize cpu --threads pipelined --npu sync --sink display)  # 3 threads, queues of 2
O4=(--latest-only --buffers 2)        # NPU always takes the newest frame, 2 camera buffers
O1=(--resize isp)                     # camera ISP outputs the letterboxed 640x480 size, no CPU resize
O3=(--npu async --inflight 2)         # asynchronous NPU calls, 2 frames in flight

phase3() {
    # Grouped batch (user decision 2026-12-11): B0 again as the same-session reference, O2 alone, then the
    # ladder with and without O4 (O4 showed no effect in the smoke test). Light pass only; the stage view
    # of the final pipeline comes from the final confirmation run. Repeats interleaved.
    # O2 x5 (protocol: fallback Level C needs 5 repeats), everything else x3. 23 runs, about 15 min.
    local rep
    for rep in $(seq 5); do
        echo "[batch] ===== phase3 repeat $rep / 5 ====="
        local L=(--instrument light --warmup "$WARMUP" --duration "$DURATION" --out @OUT@)
        run O2_light "$PY" "$HERE/pipeline.py" "${O2[@]}" "${L[@]}"
        [ "$rep" -le 3 ] || continue
        run B0_light       "$PY" "$HERE/pipeline.py" "${B0[@]}" "${L[@]}"
        run O2O4_light     "$PY" "$HERE/pipeline.py" "${O2[@]}" "${O4[@]}" "${L[@]}"
        run O2O4O1_light   "$PY" "$HERE/pipeline.py" "${O2[@]}" "${O4[@]}" "${O1[@]}" "${L[@]}"
        run O2O4O1O3_light "$PY" "$HERE/pipeline.py" "${O2[@]}" "${O4[@]}" "${O1[@]}" "${O3[@]}" "${L[@]}"
        run O2O1_light     "$PY" "$HERE/pipeline.py" "${O2[@]}" "${O1[@]}" "${L[@]}"
        run O2O1O3_light   "$PY" "$HERE/pipeline.py" "${O2[@]}" "${O1[@]}" "${O3[@]}" "${L[@]}"
    done
}

# Final configuration chosen at Gate 3 (LOG.md): B0 + O2 + O1. O4 and O3 reverted (no significant effect).
FINAL=("${O2[@]}" "${O1[@]}")

final() {
    # Final confirmation run (PROTOCOL.md Phase 3 end): B0 and FINAL light x5 each, back to back in one
    # session (alternating, so drift hits both equally); FINAL heavy x3 for the "after" bar of Fig 2.
    # These are the numbers the poster quotes. 13 runs.
    local rep
    for rep in $(seq 5); do
        echo "[batch] ===== final repeat $rep / 5 ====="
        local L=(--instrument light --warmup "$WARMUP" --duration "$DURATION" --out @OUT@)
        run B0_light    "$PY" "$HERE/pipeline.py" "${B0[@]}" "${L[@]}"
        run FINAL_light "$PY" "$HERE/pipeline.py" "${FINAL[@]}" "${L[@]}"
        [ "$rep" -le 3 ] || continue
        run FINAL_heavy "$PY" "$HERE/pipeline.py" "${FINAL[@]}" --instrument heavy \
            --warmup "$WARMUP" --duration "$DURATION" --out @OUT@
    done
}

LINK="$(cat /sys/bus/pci/devices/0001:01:00.0/current_link_speed)"
need_link() {   # need_link "<speed>": refuse to run unless the Hailo PCIe link runs at that speed
    if [ "$LINK" != "$1" ]; then echo "[batch] PCIe link is '$LINK', this phase needs '$1'. Check config.txt + reboot."; exit 1; fi
}

pcie_gen2() {
    # Extra test (not in the protocol): NPU-only benchmark with the link forced to Gen2 (5 GT/s, half of Gen3).
    # Compare with phase1 1B_npu_only (Gen3). Tests the hypothesis that the x1 link limits NPU-only FPS.
    local rep
    for rep in $(seq "$REPEATS"); do
        echo "[batch] ===== pcie_gen2 repeat $rep / $REPEATS ====="
        run 1B_npu_only_gen2 bash -c 'hailortcli benchmark -t "$3" --batch-size 1 --csv "$1.csv" "$2" > "$1.txt" 2>&1' _ @OUT@ "$HEF" "$DURATION"
    done
}

case "$PHASE" in
    phase1) need_link "8.0 GT/s PCIe"; phase1 ;;
    phase2) need_link "8.0 GT/s PCIe"; phase2 ;;
    phase3) need_link "8.0 GT/s PCIe"; phase3 ;;
    final) need_link "8.0 GT/s PCIe"; final ;;
    pcie_gen2) need_link "5.0 GT/s PCIe"; pcie_gen2 ;;
    *) echo "unknown phase '$PHASE' (later phases are added after their gate)"; exit 1 ;;
esac
echo "[batch] $PHASE done $(date +%H:%M:%S). Restart Claude Code to analyse."
