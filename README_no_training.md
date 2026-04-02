# YOLOv8 Ball Detection - No Training (Pretrained Model)

This guide is for a fast test with `yolov8n.pt`.

## 1. Requirements

- macOS / Linux / Windows
- Python 3.10+
- Input video (example: `rgb.avi`)

## 2. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -U ultralytics opencv-python torch torchvision torchaudio
```

## 3. Run everything (recommended)

```bash
make all-pretrained VIDEO=rgb.avi DEVICE=auto
```

This creates all challenge outputs in `output/`.

## 4. Run only one step

```bash
# 2D detection video
make 2d-pretrained VIDEO=rgb.avi DEVICE=auto

# trajectory video (trail + future prediction)
make trajectory-pretrained VIDEO=rgb.avi DEVICE=auto

# 3D table + 3D overlay video
make 3d-pretrained VIDEO=rgb.avi DEVICE=auto

# top-view map video + csv (runs 3d first)
make map-pretrained VIDEO=rgb.avi DEVICE=auto
```

## 5. Output files

- `output/2_1_2d_detection/ball_detection_2d.avi`
- `output/2_2_3d_detection/ball_3d_estimation.csv`
- `output/2_2_3d_detection/ball_3d_overlay.avi`
- `output/2_3_trajectory_tracking/ball_trajectory_overlay.avi`
- `output/2_4_top_view_map/top_view_map.avi`
- `output/2_4_top_view_map/top_view_positions.csv`

## 6. Notes (what was used)

- Model: YOLOv8n pretrained on COCO
- Target class for pretrained model: `sports ball`
- Tracking: center trail + short future prediction
- Stability: camera-motion compensation to reduce false ball motion
- 3D: pinhole approximation with known ball diameter
- Top-view: estimated camera path + world ball path

## 7. Limits

- Pretrained model can miss very small balls.
- 3D and top-view from RGB only are approximate.

## 8. Full technical notes

For a complete explanation of each challenge step and formulas, see:

- `TECHNICAL_DOCUMENTATION.md`
