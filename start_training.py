import argparse
import torch
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description='Antrenare YOLOv8 pentru detectie mingea de fotbal')
    parser.add_argument('--model', default='yolov8n.pt', help='Model backbone (e.g., yolov8n.pt, yolov8s.pt)')
    parser.add_argument('--data', default='data.yaml', help='Cale catre data config (YAML)')
    parser.add_argument('--epochs', type=int, default=50, help='Numar de epoci')
    parser.add_argument('--imgsz', type=int, default=640, help='Dimensiune imagine')
    parser.add_argument('--batch', type=int, default=16, help='Batch size')
    parser.add_argument('--device', default='auto', help="'auto', 'mps', 'cpu' sau '0' (CUDA)")
    parser.add_argument('--project', default='proiect_fotbal', help='Director de output ULTRALYTICS')
    parser.add_argument('--name', default='antrenare_minge', help='Nume experienta')
    parser.add_argument('--exist-ok', action='store_true', help='Suprascrie folderul project/name daca exista')
    return parser.parse_args()


def resolve_device(device_arg):
    if device_arg != 'auto':
        return device_arg

    if torch.backends.mps.is_available():
        return 'mps'

    if torch.cuda.is_available():
        return '0'

    return 'cpu'


def main():
    args = parse_args()
    model = YOLO(args.model)
    device = resolve_device(args.device)

    print(f'Folosesc device: {device}')

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=args.exist_ok,
    )


if __name__ == '__main__':
    main()