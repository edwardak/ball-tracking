# YOLOv8 Ball Detection - With Custom Training

This guide shows the full pipeline with training on your own dataset.

## 1. Requirements

- macOS (Apple Silicon recommended)
- Python 3.10+
- YOLO dataset layout: `train/`, `valid/`, `test/`, `data.yaml`

## 2. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -U ultralytics opencv-python torch torchvision torchaudio
```

Check Apple MPS:

```bash
python3 -c "import torch; print(torch.__version__, torch.backends.mps.is_available(), torch.backends.mps.is_built())"
```

## 3. Train the model

Quick profile:

```bash
python3 start_training.py \
  --model yolov8n.pt \
  --epochs 10 \
  --imgsz 512 \
  --batch 16 \
  --device auto \
  --project output/models \
  --name quick \
  --exist-ok
```

Full profile (fine-tune from quick):

```bash
python3 start_training.py \
  --model output/models/quick/weights/best.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 16 \
  --device auto \
  --project output/models \
  --name full \
  --exist-ok
```

Final model:

```text
output/models/full/weights/best.pt
```

## 4. Run all challenge outputs

Best option:

```bash
make all-trained VIDEO=rgb.avi DEVICE=auto
```

Output folders:

- `output/2_1_2d_detection/ball_detection_2d.avi`
- `output/2_2_3d_detection/ball_3d_estimation.csv`
- `output/2_2_3d_detection/ball_3d_overlay.avi`
- `output/2_3_trajectory_tracking/ball_trajectory_overlay.avi`
- `output/2_4_top_view_map/top_view_map.avi`
- `output/2_4_top_view_map/top_view_positions.csv`

## 5. Notes (what was used)

- Detection: YOLOv8 (`ultralytics`)
- 2D tracking: center trail with smoothing
- Future path: short trajectory prediction from recent motion
- Camera-motion fix: global optical flow compensation
- 3D estimate: pinhole camera model + known football diameter
- Top-view map: camera path + ball path projected on ground plane

## 6. Simple troubleshooting

- On Mac, use `DEVICE=auto` or `DEVICE=mps`.
- If trajectory is noisy, increase `--predict-min-speed`.

## 7. Full technical notes

For a complete explanation of each challenge step and formulas, see:

- `TECHNICAL_DOCUMENTATION.md`
