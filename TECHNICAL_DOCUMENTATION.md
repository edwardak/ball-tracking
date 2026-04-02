# Technical Documentation (Step by Step)

This document explains how each challenge step was implemented, with the key formulas.

## 0. Pipeline Overview

Input:
- RGB video (`rgb.avi`)

Main scripts:
- `track_ball_video.py` for 2D detection, tracking, and future trajectory prediction
- `estimate_ball_3d.py` for 3D position and distance table
- `generate_top_view_map.py` for the top-view 2D map

Main outputs:
- `output/2_1_2d_detection/ball_detection_2d.avi`
- `output/2_2_3d_detection/ball_3d_estimation.csv`
- `output/2_2_3d_detection/ball_3d_overlay.avi`
- `output/2_3_trajectory_tracking/ball_trajectory_overlay.avi`
- `output/2_4_top_view_map/top_view_map.avi`
- `output/2_4_top_view_map/top_view_positions.csv`

---

## 2.1 2D Football Detection

### Method

We use YOLOv8 object detection (`ultralytics`) to detect the ball in each frame.

- Custom model class example: `soccerball`
- Pretrained YOLOv8n class: `sports ball`

For each frame:
1. Run detector.
2. Keep detections for the target class.
3. Use the best confidence box as the main ball state.
4. Draw box, center point, and score.

### Output

- Video with 2D detections.

---

## 2.2 3D Football Detection (x, y, z, distance)

### Goal

Estimate ball position in meters relative to the camera for each frame.

### Camera model

We use the pinhole camera approximation and known real ball diameter.

Given:
- $D$: real ball diameter (meters), default $D = 0.22$
- $d$: observed ball diameter in pixels
- $f_x, f_y$: focal lengths in pixels
- $c_x, c_y$: principal point in pixels
- $(u, v)$: ball center in image pixels

Depth (forward axis) is estimated as:

$$
Z = \frac{f \cdot D}{d}
$$

where $f$ is the average focal length $f = (f_x + f_y)/2$.

Then camera-relative 3D coordinates:

$$
X = \frac{(u-c_x)\cdot Z}{f_x}
$$

$$
Y = \frac{(v-c_y)\cdot Z}{f_y}
$$

Distance to camera:

$$
\text{distance} = \sqrt{X^2 + Y^2 + Z^2}
$$

### Output

CSV table with time series:
- frame, time_s, x_m, y_m, z_m, distance_m, confidence

This CSV opens directly in Excel.

---

## 2.3 Trajectory Tracking + Future Prediction

### Tracking

Ball center is tracked over time as a trail.

To reduce jitter, center smoothing is used (EMA):

$$
S_t = \alpha C_t + (1-\alpha) S_{t-1}
$$

where:
- $C_t$ = current detected center
- $S_t$ = smoothed center
- $\alpha$ = smoothing factor (`center-smooth-alpha`)

### Camera-motion compensation

When camera moves, raw image coordinates create false ball motion.

Fix:
1. Estimate global frame motion from optical flow (background features).
2. Compute median translation $(\Delta x, \Delta y)$ per frame.
3. Accumulate camera shift over time.
4. Track/predict in motion-compensated coordinates.
5. Reproject to current frame for drawing.

### Future trajectory prediction

From recent smoothed points, estimate velocity and acceleration.

Discrete model:

$$
x_{t+1} = x_t + v_x + \frac{1}{2}a_x
$$

$$
v_{x,t+1} = v_{x,t} + a_x
$$

(and same for $y$).

A damping factor is applied to avoid unstable long extrapolation.

Speed gating is used:
- no prediction for very low speed (`predict-min-speed`)
- no prediction for outlier high speed (`predict-max-speed`)

This prevents random prediction when the ball is almost still.

### Output

- Video with history trail + predicted future path overlay.

---

## 2.4 Top-view 2D Map (Ball + Camera)

### Goal

Build a bird's-eye map that shows both camera and ball trajectories on ground plane.

### Method summary

Inputs:
- RGB video
- 3D CSV from step 2.2

Process:
1. Estimate camera frame-to-frame motion (optical flow + affine model).
2. Integrate camera translation/yaw into a world-like 2D state $(x_w, z_w, \theta)$.
3. Convert ball camera coordinates into world coordinates using camera pose.
4. Draw both trajectories on a top-view canvas.

Transform (2D yaw rotation):

$$
\begin{bmatrix}x_w \\ z_w\end{bmatrix}
=
\begin{bmatrix}
\cos\theta & -\sin\theta \\
\sin\theta & \cos\theta
\end{bmatrix}
\begin{bmatrix}x_c \\ z_c\end{bmatrix}
+
\begin{bmatrix}x_{cam} \\ z_{cam}\end{bmatrix}
$$

### Output

- Top-view video (`top_view_map.avi`)
- Top-view position CSV (`top_view_positions.csv`)

---

## Notes and Limits

- 3D and top-view are monocular RGB approximations.
- Intrinsic calibration quality strongly affects metric accuracy.
- Long sequences can drift without depth/IMU fusion.
- For higher accuracy, fuse with RealSense depth/IMU and refine calibration.

---

## Reproducible Commands

Pretrained full pipeline:

```bash
make all-pretrained VIDEO=rgb.avi DEVICE=auto
```

Custom-trained full pipeline:

```bash
make all-trained VIDEO=rgb.avi DEVICE=auto
```
