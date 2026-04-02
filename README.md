# YOLOv8 Ball Tracking Project

This project has two simple guides:

- With custom training: `README_train.md`
- Without training (pretrained YOLOv8): `README_no_training.md`

## Which one to use

- Use `README_train.md` if you want better accuracy for your own scene.
- Use `README_no_training.md` if you want a quick test on `rgb.avi`.

## Main scripts

- `start_training.py`: train a YOLOv8 model
- `track_ball_video.py`: 2D detection + trail + future trajectory prediction
- `estimate_ball_3d.py`: estimate `(x, y, z)` and distance over time
- `generate_top_view_map.py`: build top-view 2D map with camera + ball paths

## Detailed documentation

- Step-by-step implementation and formulas: `TECHNICAL_DOCUMENTATION.md`

## Automation

Use `Makefile` to run the full pipeline:

```bash
# quick test with pretrained model
make all-pretrained VIDEO=rgb.avi DEVICE=auto

# full flow with training
make all-trained VIDEO=rgb.avi DEVICE=auto
```

