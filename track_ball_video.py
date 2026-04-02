import argparse
from collections import deque
import math
import cv2
import torch
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description='Detectie si overlay minge in video AVI cu YOLOv8')
    parser.add_argument('--model', default='yolov8n.pt', help='Model YOLOv8 antrenat')
    parser.add_argument('--source', required=True, help='Fiser video de intrare (ex: input.avi)')
    parser.add_argument('--output', default='output.avi', help='Fisier video de iesire (ex: output.avi)')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='IOU threshold')
    parser.add_argument('--device', default='auto', help="'auto', 'mps', 'cpu' sau '0' (CUDA)")
    parser.add_argument('--display', action='store_true', help='Afiseaza preview in timp real')
    parser.add_argument('--class', dest='class_name', default='soccerball', help='Clasa tintita (default: soccerball)')
    parser.add_argument('--trail-length', type=int, default=30, help='Numar de centre pastrate pentru traseu')
    parser.add_argument('--trail-thickness', type=int, default=2, help='Grosimea liniei traseului')
    parser.add_argument('--predict-steps', type=int, default=15, help='Numar de puncte prezise in viitor')
    parser.add_argument('--predict-thickness', type=int, default=2, help='Grosimea liniei de predictie')
    parser.add_argument('--predict-min-speed', type=float, default=2.0, help='Prag minim viteza (px/frame) pentru predictie')
    parser.add_argument('--predict-max-speed', type=float, default=80.0, help='Prag maxim viteza (px/frame) pentru predictie')
    parser.add_argument('--center-smooth-alpha', type=float, default=0.35, help='EMA pentru stabilizarea centrului (0..1)')
    parser.add_argument('--disable-camera-motion-comp', action='store_true', help='Dezactiveaza compensarea miscarii camerei')
    return parser.parse_args()


def resolve_device(device_arg):
    if device_arg != 'auto':
        return device_arg

    if torch.backends.mps.is_available():
        return 'mps'

    if torch.cuda.is_available():
        return '0'

    return 'cpu'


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


def _median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2 == 1:
        return vals[mid]
    return 0.5 * (vals[mid - 1] + vals[mid])


def estimate_global_motion(prev_gray, gray):
    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=500,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7,
    )
    if prev_pts is None or len(prev_pts) < 20:
        return 0.0, 0.0

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev_pts, None)
    if next_pts is None or status is None:
        return 0.0, 0.0

    good_prev = prev_pts[status.flatten() == 1].reshape(-1, 2)
    good_next = next_pts[status.flatten() == 1].reshape(-1, 2)
    if len(good_prev) < 20 or len(good_next) < 20:
        return 0.0, 0.0

    dx_values = (good_next[:, 0] - good_prev[:, 0]).tolist()
    dy_values = (good_next[:, 1] - good_prev[:, 1]).tolist()
    dx = float(_median(dx_values))
    dy = float(_median(dy_values))
    return dx, dy


def predict_future_points(points, max_steps, min_speed, max_speed):
    if max_steps <= 0 or len(points) < 3:
        return []

    sample = points[-6:] if len(points) > 6 else points
    velocities = []
    for i in range(1, len(sample)):
        vx_i = sample[i][0] - sample[i - 1][0]
        vy_i = sample[i][1] - sample[i - 1][1]
        velocities.append((vx_i, vy_i))

    if len(velocities) < 2:
        return []

    vx = _median([v[0] for v in velocities])
    vy = _median([v[1] for v in velocities])
    speed = math.hypot(vx, vy)

    # Evita predictii haotice cand mingea sta aproape pe loc sau exista outliers.
    if speed < min_speed or speed > max_speed:
        return []

    ax = 0.0
    ay = 0.0
    if len(velocities) >= 3:
        prev_vx = _median([v[0] for v in velocities[:-1]])
        prev_vy = _median([v[1] for v in velocities[:-1]])
        ax = (vx - prev_vx) * 0.4
        ay = (vy - prev_vy) * 0.4

    x = float(points[-1][0])
    y = float(points[-1][1])

    predicted = []
    for _ in range(max_steps):
        x += vx + 0.5 * ax
        y += vy + 0.5 * ay
        vx += ax
        vy += ay

        ax *= 0.90
        ay *= 0.90
        vx *= 0.97
        vy *= 0.97

        predicted.append((int(round(x)), int(round(y))))

    return predicted


def main():
    args = parse_args()
    device = resolve_device(args.device)
    trail_points = deque(maxlen=max(1, args.trail_length))
    smooth_center = None
    cumulative_shift_x = 0.0
    cumulative_shift_y = 0.0
    prev_gray = None

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f'Nu pot deschide inputul video: {args.source}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    model = YOLO(args.model)
    class_id = resolve_class_id(model, args.class_name)
    if class_id is None:
        raise RuntimeError(
            f"Clasa '{args.class_name}' nu exista in model. Clase disponibile: {model.names}"
        )

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if prev_gray is not None and not args.disable_camera_motion_comp:
            dx, dy = estimate_global_motion(prev_gray, gray)
            cumulative_shift_x += dx
            cumulative_shift_y += dy
        prev_gray = gray

        results = model.predict(
            source=frame,
            conf=args.conf,
            iou=args.iou,
            classes=[class_id],
            device=device,
            verbose=False,
        )
        boxes = results[0].boxes
        best_center = None
        best_conf = -1.0

        for box in boxes:
            if int(box.cls) != class_id:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf)
            center = ((x1 + x2) // 2, (y1 + y2) // 2)

            if conf > best_conf:
                best_conf = conf
                best_center = center

            # desenare box si centrat
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, center, 4, (0, 0, 255), -1)
            cv2.putText(frame, f'{args.class_name} {conf:.2f}', (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # desenare traiectorie (optional): aici doar punct curent, se poate salva intr-o lista
            cv2.circle(frame, center, 1, (0, 0, 255), -1)

        if best_center is not None:
            bx, by = float(best_center[0]), float(best_center[1])
            if not args.disable_camera_motion_comp:
                bx -= cumulative_shift_x
                by -= cumulative_shift_y
            alpha = max(0.0, min(1.0, args.center_smooth_alpha))
            if smooth_center is None:
                smooth_center = (bx, by)
            else:
                sx = (alpha * bx) + ((1.0 - alpha) * smooth_center[0])
                sy = (alpha * by) + ((1.0 - alpha) * smooth_center[1])
                smooth_center = (sx, sy)
            trail_points.append(smooth_center)

        if len(trail_points) > 1:
            pts = list(trail_points)
            for i in range(1, len(pts)):
                p1x = pts[i - 1][0]
                p1y = pts[i - 1][1]
                p2x = pts[i][0]
                p2y = pts[i][1]
                if not args.disable_camera_motion_comp:
                    p1x += cumulative_shift_x
                    p1y += cumulative_shift_y
                    p2x += cumulative_shift_x
                    p2y += cumulative_shift_y
                p1 = (int(round(p1x)), int(round(p1y)))
                p2 = (int(round(p2x)), int(round(p2y)))
                cv2.line(frame, p1, p2, (255, 200, 0), args.trail_thickness)

            future_pts = predict_future_points(
                pts,
                args.predict_steps,
                args.predict_min_speed,
                args.predict_max_speed,
            )
            if len(future_pts) > 1:
                for i in range(1, len(future_pts)):
                    f1x = float(future_pts[i - 1][0])
                    f1y = float(future_pts[i - 1][1])
                    f2x = float(future_pts[i][0])
                    f2y = float(future_pts[i][1])
                    if not args.disable_camera_motion_comp:
                        f1x += cumulative_shift_x
                        f1y += cumulative_shift_y
                        f2x += cumulative_shift_x
                        f2y += cumulative_shift_y
                    f1 = (int(round(f1x)), int(round(f1y)))
                    f2 = (int(round(f2x)), int(round(f2y)))
                    cv2.line(frame, f1, f2, (0, 140, 255), args.predict_thickness)
            if len(future_pts) >= 1:
                fx = float(future_pts[-1][0])
                fy = float(future_pts[-1][1])
                if not args.disable_camera_motion_comp:
                    fx += cumulative_shift_x
                    fy += cumulative_shift_y
                cv2.circle(frame, (int(round(fx)), int(round(fy))), 4, (0, 165, 255), -1)

        out.write(frame)

        if args.display:
            cv2.imshow('Overlay Ball Detection', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f'Video procesat: {args.output}, cadre: {frame_idx}')


if __name__ == '__main__':
    main()