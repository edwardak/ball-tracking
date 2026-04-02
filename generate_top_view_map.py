import argparse
import csv
import math

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a top-view 2D map video with camera and ball trajectories. "
            "Uses frame-to-frame background motion + camera-relative ball positions from CSV."
        )
    )
    parser.add_argument("--source", required=True, help="Input video path (e.g. rgb.avi)")
    parser.add_argument(
        "--ball-csv",
        default="ball_3d_estimation.csv",
        help="CSV from estimate_ball_3d.py containing frame,time_s,x_m,y_m,z_m,distance_m,confidence",
    )
    parser.add_argument("--output-video", default="top_view_map.avi", help="Output top-view video")
    parser.add_argument("--output-csv", default="top_view_positions.csv", help="Output CSV with world positions")
    parser.add_argument("--canvas-width", type=int, default=1000, help="Top-view canvas width in px")
    parser.add_argument("--canvas-height", type=int, default=1000, help="Top-view canvas height in px")
    parser.add_argument("--px-per-meter", type=float, default=35.0, help="Map scale in pixels per meter")
    parser.add_argument("--trail-length", type=int, default=300, help="Trajectory history length")
    parser.add_argument("--feature-count", type=int, default=700, help="Max tracked background features")
    parser.add_argument("--show", action="store_true", help="Display top-view live")
    return parser.parse_args()


def read_ball_rows(csv_path):
    rows = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            frame = int(r["frame"])
            x_m = None if r["x_m"] == "" else float(r["x_m"])
            z_m = None if r["z_m"] == "" else float(r["z_m"])
            time_s = float(r["time_s"]) if r.get("time_s") else 0.0
            rows[frame] = {
                "time_s": time_s,
                "x_m": x_m,
                "z_m": z_m,
            }
    return rows


def detect_features(gray, max_corners):
    return cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max_corners,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7,
    )


def estimate_motion(prev_gray, gray, prev_pts):
    if prev_pts is None or len(prev_pts) < 8:
        return None, None, None

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None)
    if next_pts is None or status is None:
        return None, None, None

    good_prev = prev_pts[status.flatten() == 1]
    good_next = next_pts[status.flatten() == 1]

    if len(good_prev) < 8 or len(good_next) < 8:
        return None, None, None

    mat, inliers = cv2.estimateAffinePartial2D(
        good_prev,
        good_next,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
    )

    if mat is None:
        return None, good_next.reshape(-1, 1, 2), None

    a = mat[0, 0]
    b = mat[1, 0]
    tx = mat[0, 2]
    ty = mat[1, 2]
    theta_scene = math.atan2(b, a)

    return (tx, ty, theta_scene), good_next.reshape(-1, 1, 2), inliers


def world_to_canvas(x_m, z_m, origin_px, px_per_m):
    ox, oy = origin_px
    px = int(round(ox + x_m * px_per_m))
    py = int(round(oy - z_m * px_per_m))
    return px, py


def draw_grid(img, origin_px, px_per_m, step_m=1.0):
    h, w = img.shape[:2]
    ox, oy = origin_px
    step = max(1, int(step_m * px_per_m))

    for x in range(ox % step, w, step):
        cv2.line(img, (x, 0), (x, h), (35, 35, 35), 1)
    for y in range(oy % step, h, step):
        cv2.line(img, (0, y), (w, y), (35, 35, 35), 1)

    cv2.line(img, (0, oy), (w, oy), (70, 70, 70), 1)
    cv2.line(img, (ox, 0), (ox, h), (70, 70, 70), 1)


def main():
    args = parse_args()

    ball_rows = read_ball_rows(args.ball_csv)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        args.output_video,
        cv2.VideoWriter_fourcc(*"XVID"),
        fps,
        (args.canvas_width, args.canvas_height),
    )

    # Approximate focal length in pixels for scale conversion from image motion to meters.
    fx_approx = 922.0 * (width / 1280.0)

    # World state on ground plane (x right, z forward).
    cam_x_w = 0.0
    cam_z_w = 0.0
    cam_yaw_w = 0.0

    cam_traj = []
    ball_traj = []
    output_rows = []

    origin = (args.canvas_width // 2, args.canvas_height - 120)

    ok, prev = cap.read()
    if not ok:
        raise RuntimeError("Empty video stream")

    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    prev_pts = detect_features(prev_gray, args.feature_count)

    frame_idx = 1

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        motion, tracked_pts, _ = estimate_motion(prev_gray, gray, prev_pts)

        row = ball_rows.get(frame_idx, None)
        z_for_scale = None
        if row is not None and row["z_m"] is not None:
            z_for_scale = row["z_m"]
        else:
            z_for_scale = 6.0

        if motion is not None:
            tx, ty, theta_scene = motion

            # Camera motion is inverse of observed scene motion.
            cam_dx_img = -tx
            cam_dz_img = -ty

            meters_per_px = max(0.0001, z_for_scale / fx_approx)
            cam_dx_cam = cam_dx_img * meters_per_px
            cam_dz_cam = cam_dz_img * meters_per_px

            # Camera yaw change is inverse of scene rotation.
            yaw_delta = -theta_scene

            # Integrate camera translation in world frame.
            cos_yaw = math.cos(cam_yaw_w)
            sin_yaw = math.sin(cam_yaw_w)
            dx_w = (cos_yaw * cam_dx_cam) - (sin_yaw * cam_dz_cam)
            dz_w = (sin_yaw * cam_dx_cam) + (cos_yaw * cam_dz_cam)
            cam_x_w += dx_w
            cam_z_w += dz_w
            cam_yaw_w += yaw_delta

        cam_traj.append((cam_x_w, cam_z_w))
        if len(cam_traj) > args.trail_length:
            cam_traj.pop(0)

        ball_x_w = None
        ball_z_w = None
        if row is not None and row["x_m"] is not None and row["z_m"] is not None:
            bx_cam = row["x_m"]
            bz_cam = row["z_m"]

            cos_yaw = math.cos(cam_yaw_w)
            sin_yaw = math.sin(cam_yaw_w)
            bx_w_rel = (cos_yaw * bx_cam) - (sin_yaw * bz_cam)
            bz_w_rel = (sin_yaw * bx_cam) + (cos_yaw * bz_cam)

            ball_x_w = cam_x_w + bx_w_rel
            ball_z_w = cam_z_w + bz_w_rel
            ball_traj.append((ball_x_w, ball_z_w))
            if len(ball_traj) > args.trail_length:
                ball_traj.pop(0)

        canvas = np.zeros((args.canvas_height, args.canvas_width, 3), dtype=np.uint8)
        draw_grid(canvas, origin, args.px_per_meter, step_m=1.0)

        for i in range(1, len(cam_traj)):
            p1 = world_to_canvas(cam_traj[i - 1][0], cam_traj[i - 1][1], origin, args.px_per_meter)
            p2 = world_to_canvas(cam_traj[i][0], cam_traj[i][1], origin, args.px_per_meter)
            cv2.line(canvas, p1, p2, (0, 180, 255), 2)

        for i in range(1, len(ball_traj)):
            p1 = world_to_canvas(ball_traj[i - 1][0], ball_traj[i - 1][1], origin, args.px_per_meter)
            p2 = world_to_canvas(ball_traj[i][0], ball_traj[i][1], origin, args.px_per_meter)
            cv2.line(canvas, p1, p2, (0, 255, 0), 2)

        cam_px = world_to_canvas(cam_x_w, cam_z_w, origin, args.px_per_meter)
        cv2.circle(canvas, cam_px, 6, (0, 200, 255), -1)

        heading_tip = (
            int(cam_px[0] + 18 * math.sin(cam_yaw_w)),
            int(cam_px[1] - 18 * math.cos(cam_yaw_w)),
        )
        cv2.arrowedLine(canvas, cam_px, heading_tip, (0, 220, 255), 2, tipLength=0.35)

        if ball_x_w is not None and ball_z_w is not None:
            ball_px = world_to_canvas(ball_x_w, ball_z_w, origin, args.px_per_meter)
            cv2.circle(canvas, ball_px, 6, (0, 255, 0), -1)

        cv2.putText(canvas, "Top-View Map (Ground Plane)", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2)
        cv2.putText(canvas, "Camera trajectory", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 2)
        cv2.putText(canvas, "Ball trajectory", (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        writer.write(canvas)

        if args.show:
            cv2.imshow("Top View", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        time_s = float(frame_idx / fps)
        output_rows.append(
            {
                "frame": frame_idx,
                "time_s": round(time_s, 4),
                "camera_x_m": round(cam_x_w, 4),
                "camera_z_m": round(cam_z_w, 4),
                "camera_yaw_rad": round(cam_yaw_w, 6),
                "ball_world_x_m": "" if ball_x_w is None else round(ball_x_w, 4),
                "ball_world_z_m": "" if ball_z_w is None else round(ball_z_w, 4),
            }
        )

        prev_gray = gray
        prev_pts = tracked_pts if tracked_pts is not None and len(tracked_pts) >= 8 else detect_features(gray, args.feature_count)

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "frame",
            "time_s",
            "camera_x_m",
            "camera_z_m",
            "camera_yaw_rad",
            "ball_world_x_m",
            "ball_world_z_m",
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(output_rows)

    print(f"Saved top-view video: {args.output_video}")
    print(f"Saved top-view table: {args.output_csv}")


if __name__ == "__main__":
    main()
