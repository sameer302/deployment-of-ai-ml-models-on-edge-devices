# Environment record (PROTOCOL §2.2)

Recorded 2026-12-11.

## Hardware
| Item | Value |
|---|---|
| Board | Raspberry Pi 5 Model B Rev 1.1, 16 GB (15 GiB visible) |
| Cooling | Official active cooler (fan hwmon present; 0 rpm at 46.1 °C idle) |
| NPU | Hailo-8L AI Acc M.2 B+M key module (Part HM21LB1C2LAE, serial HLDDLBB243502664). Device architecture HAILO8L; board name reported as "Hailo-8"; PCI id shows "Hailo-8 AI Processor (rev 01)" (same PCI id for both chips) |
| PCIe | `dtparam=pciex1_gen=3` in `/boot/firmware/config.txt` (line 52). Link: 8.0 GT/s (Gen3), width x1 (from `/sys/bus/pci/devices/0001:01:00.0/current_link_speed`, `current_link_width`) |
| Camera | OV5647 (2592x1944 10-bit GBRG) on CSI, `camera_auto_detect=1` |
| Sink | HDMI monitor, labwc desktop, OpenCV window through Xwayland (`DISPLAY=:0`). `sink=display` for all comparisons |
| Ambient temperature | Kept fixed by the user (value not recorded, user decision 2026-12-11) |
| Overclock | None (no `arm_freq`, `over_voltage`, `force_turbo` in config.txt) |

## Software
| Item | Value |
|---|---|
| OS | Debian GNU/Linux 13 (trixie) |
| Kernel | `Linux raspberrypi-5 6.18.60+rpt-rpi-2712 #1 SMP PREEMPT Debian 1:6.18.60-1+rpt1 (2026-11-03) aarch64` |
| Firmware (`vcgencmd version`) | 2025/12/08 19:29:54, version 2226a853 (release) (embedded) |
| HailoRT | 4.23.0 (CLI, python3-hailort 4.23.0-1, PCIe driver 4.23.0); NPU firmware 4.23.0 |
| hailo-all / tappas | 5.1.1 / 5.1.0 |
| libcamera | 0.8.0+rpt20261104-1 |
| Picamera2 | 0.3.39 (apt `python3-picamera2`) |
| rpicam-apps | 1.15.0 |
| Python | 3.13.5, venv `venv_vision` (`include-system-site-packages = true`) |
| Key packages (venv_vision) | numpy 2.2.4, opencv-python 4.13.0.92, torch 2.12.0, ultralytics 8.4.54, matplotlib 3.10.9. Full list: `pip_freeze_venv_vision.txt` |

## CPU governor
At recording time: `ondemand` on all 4 cores. Must be `performance` for official runs: `run_batch.sh` sets it
(with sudo) and logs it before each batch.

## Camera sensor modes (`rpicam-hello --list-cameras`)
| Mode | Max FPS | Sensor crop | Field of view |
|---|---|---|---|
| 640x480 | 62.50 | (16, 0)/2560x1920 | near-full FOV, 4x4 binned/skipped |
| 1296x972 | 46.34 | (0, 0)/2592x1944 | full FOV, 2x2 binned |
| 1920x1080 | 32.81 | (348, 434)/1928x1080 | cropped centre, no binning |
| 2592x1944 | 15.63 | (0, 0)/2592x1944 | full FOV, full resolution |

## Model
| Item | Value |
|---|---|
| File | `aiml_models/pre-built_models/vision/object_detection/hailo8l_npu/yolov11n.hef` (10,443,971 bytes) |
| sha256 | `93396b9c1a7f8afb9b2dd9e4b50dcb30d1dcec6e6b88eb1cc03b3e4afc0bb4fa` |
| Source | Hailo Model Zoo (tracked in git in commit a2c2519) |
| Compiled for | HAILO8L; network group `yolov11n`, multi-context, 5 contexts |
| Input | `yolov11n/input_layer1` UINT8 NHWC 640x640x3 |
| Output | `yolov11n/yolov8_nms_postprocess` FLOAT32, HAILO NMS BY CLASS (80 classes, max 100 boxes/class) |
| NMS on chip | Yes: YOLOV8 post-process op, score threshold 0.20, IoU 0.70 |
| Batch size | 1 for every live-pipeline run |
