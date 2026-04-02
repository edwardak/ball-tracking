import argparse
import csv
import math

import cv2
import torch
from ultralytics import YOLO


# Approximate Intel RealSense D435i RGB intrinsics for 1280x720.
DEFAULT_FX = 922.0
DEFAULT_FY = 922.0
DEFAULT_CX = 640.0
DEFAULT_CY = 360.0
DEFAULT_CALIB_WIDTH = 1280
DEFAULT_CALIB_HEIGHT = 720


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Estimate ball 3D position (x, y, z) and camera-relative distance from RGB video "
            "using known ball diameter and camera intrinsics."
        )
    )
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path")
    parser.add_argument("--source", required=True, help="Input video path (e.g., rgb.avi)")
    parser.add_argument("--output-csv", default="ball_3d_estimation.csv", help="Output CSV file path")
    parser.add_argument("--class-name", default="soccerball", help="Target class name")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    parser.add_argument("--device", default="auto", help="'auto', 'mps', 'cpu' or '0' (CUDA)")
    parser.add_argument(
        "--ball-diameter-m",
        type=float,
        default=0.22,
        help="Ball diameter in meters (standard football is ~0.22 m)",
    )
    parser.add_argument("--fx", type=float, default=DEFAULT_FX, help="Camera focal length fx in pixels")
    parser.add_argument("--fy", type=float, default=DEFAULT_FY, help="Camera focal length fy in pixels")
    parser.add_argument("--cx", type=float, default=DEFAULT_CX, help="Camera principal point cx in pixels")
    parser.add_argument("--cy", type=float, default=DEFAULT_CY, help="Camera principal point cy in pixels")
    parser.add_argument(
        "--calib-width",
        type=int,
        default=DEFAULT_CALIB_WIDTH,
        help="Calibration image width corresponding to fx/fy/cx/cy",
    )
    parser.add_argument(
        "--calib-height",
        type=int,
        default=DEFAULT_CALIB_HEIGHT,
        help="Calibration image height corresponding to fx/fy/cx/cy",
    )
    parser.add_argument("--save-overlay", action="store_true", help="Save overlay video with 3D info")
    parser.add_argument("--overlay-output", default="ball_3d_overlay.avi", help="Overlay output video path")
    parser.add_argument("--display", action="store_true", help="Display live preview")
    return parser.parse_args()


def resolve_device(device_arg):
    if device_arg != "auto":
        return device_arg

    if torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "0"

    return "cpu"


def resolve_class_id(model, class_name):
    names = model.names

    if isinstance(names, dict):
        for class_id, value in names.items():
            if str(value).lower() == class_name.lower():
                return int(class_id)
    elif isinstance(names, list):
        for class_id, value in enumerate(names):
            if str(value).lower() == class_name.lower():
                return int(class_id)

    return None


def estimate_depth_m(ball_diameter_m, focal_px, observed_diameter_px):
    if observed_diameter_px <= 0:
        return None

    # Pinhole camera model: Z = f * D / d
    return (focal_px * ball_diameter_m) / observed_diameter_px


def main():
    args = parse_args()
    device = resolve_device(args.device)

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open input video: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    scale_x = width / float(args.calib_width)
    scale_y = height / float(args.calib_height)

    fx = args.fx * scale_x
    fy = args.fy * scale_y
    cx = args.cx * scale_x
    cy = args.cy * scale_y

    model = YOLO(args.model)
    class_id = resolve_class_id(model, args.class_name)
    if class_id is None:
        raise RuntimeError(f"Class '{args.class_name}' not found. Available classes: {model.names}")

    writer = None
    if args.save_overlay:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(args.overlay_output, fourcc, fps, (width, height))

    rows = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_idx += 1
        t_s = frame_idx / fps

        result = model.predict(
            source=frame,
            conf=args.conf,
            iou=args.iou,
            classes=[class_id],
            device=device,
            verbose=False,
        )[0]

        best = None
        best_conf = -1.0
        for box in result.boxes:
            conf = float(box.conf)
            if conf > best_conf:
                best_conf = conf
                best = box

        if best is None:
            rows.append(
                {
                    "frame": frame_idx,
                    "time_s": round(t_s, 4),
                    "x_m": "",
                    "y_m": "",
                    "z_m": "",
                    "distance_m": "",
                    "confidence": "",
                }
            )
        else:
            x1, y1, x2, y2 = map(float, best.xyxy[0].tolist())
            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0
            w = x2 - x1
            h = y2 - y1

            observed_diameter_px = (w + h) / 2.0
            z_m = estimate_depth_m(args.ball_diameter_m, (fx + fy) / 2.0, observed_diameter_px)

            if z_m is None:
                x_m = None
                y_m = None
                distance_m = None
            else:
                x_m = ((u - cx) * z_m) / fx
                y_m = ((v - cy) * z_m) / fy
                distance_m = math.sqrt((x_m * x_m) + (y_m * y_m) + (z_m * z_m))

            rows.append(
                {
                    "frame": frame_idx,
                    "time_s": round(t_s, 4),
                    "x_m": "" if x_m is None else round(x_m, 4),
                    "y_m": "" if y_m is None else round(y_m, 4),
                    "z_m": "" if z_m is None else round(z_m, 4),
                    "distance_m": "" if distance_m is None else round(distance_m, 4),
                    "confidence": round(best_conf, 4),
                }
            )

            if args.save_overlay or args.display:
                p1 = (int(x1), int(y1))
                p2 = (int(x2), int(y2))
                cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
                cv2.circle(frame, (int(u), int(v)), 4, (0, 0, 255), -1)
                if z_m is not None and distance_m is not None:
                    txt = f"{args.class_name} z={z_m:.2f}m d={distance_m:.2f}m"
                else:
                    txt = f"{args.class_name} conf={best_conf:.2f}"
                cv2.putText(frame, txt, (int(x1), max(20, int(y1) - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if writer is not None:
            writer.write(frame)

        if args.display:
            cv2.imshow("Ball 3D Estimation", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    fieldnames = ["frame", "time_s", "x_m", "y_m", "z_m", "distance_m", "confidence"]
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Saved table: {args.output_csv}")
    if args.save_overlay:
        print(f"Saved overlay video: {args.overlay_output}")
    print(f"Processed frames: {frame_idx}")


if __name__ == "__main__":
    main()
