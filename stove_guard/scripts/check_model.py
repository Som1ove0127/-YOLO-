"""Check the detection stack end to end: config -> YOLO weights -> inference -> optional ONNX.

Run from the project root:

    python scripts\\check_model.py --camera 0
    python scripts\\check_model.py --image outputs\\sample.jpg --cpu --onnx

With no camera argument the script falls back to a synthetic image so the model
interface can still be verified on a machine without a usable video device.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import yaml


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def grab_frame(camera: int | None, width: int, height: int, image: str | None = None) -> tuple[np.ndarray, str]:
    if image is not None:
        import cv2

        frame = cv2.imread(image)
        if frame is None:
            raise SystemExit(f"Cannot read image: {image}")
        return frame, f"image {image} ({frame.shape[1]}x{frame.shape[0]})"

    if camera is not None:
        import cv2

        capture = cv2.VideoCapture(camera, cv2.CAP_DSHOW)
        try:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = capture.read()
            if ok and frame is not None:
                return frame, f"camera {camera} ({frame.shape[1]}x{frame.shape[0]})"
        finally:
            capture.release()
        print(f"Camera {camera}: no frame available, falling back to a synthetic image")

    gradient = np.linspace(0, 255, width, dtype=np.float32)
    frame = np.tile(gradient, (height, 1))
    frame = np.dstack([frame, frame * 0.6, frame * 0.3]).astype(np.uint8)
    return frame, f"synthetic ({width}x{height})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the YOLO detection stack inside the project venv.")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--model", default=None, help="Override the model path from the config")
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--image", default=None, help="Run on a still image instead of the camera")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    parser.add_argument("--onnx", action="store_true", help="Also export ONNX and run it with onnxruntime")
    parser.add_argument("--save", default="outputs/check_model_frame.jpg")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    config = load_config(root / args.config)
    detection = config["detection"]
    model_path = Path(args.model or detection["model"])
    if not model_path.is_absolute():
        model_path = root / model_path
    if not model_path.exists():
        print(f"Model weights missing: {model_path}")
        return 2

    from ultralytics import YOLO

    device = "cpu" if args.cpu else (0 if _cuda_available() else "cpu")
    print(f"Model: {model_path} ({model_path.stat().st_size / 1024**2:.1f} MiB)")
    print(f"Device: {device}")

    model = YOLO(str(model_path))
    frame, source = grab_frame(args.camera, config["camera"]["width"], config["camera"]["height"], args.image)
    print(f"Frame source: {source}")
    print(f"Frame stats: shape={frame.shape}, mean={float(frame.mean()):.1f}")

    # Warm-up then timed runs, so the first-call graph build does not dominate the average.
    model.predict(frame, imgsz=detection["image_size"], conf=detection["confidence"], device=device, verbose=False)
    runs = 5
    started = time.perf_counter()
    for _ in range(runs):
        result = model.predict(
            frame, imgsz=detection["image_size"], conf=detection["confidence"], device=device, verbose=False
        )[0]
    elapsed = (time.perf_counter() - started) / runs
    print(f"Inference: {elapsed * 1000:.1f} ms/frame ({1 / elapsed:.1f} FPS, imgsz={detection['image_size']})")

    names = result.names
    boxes = result.boxes
    print(f"Detections: {0 if boxes is None else len(boxes)}")
    if boxes is not None:
        for box in boxes:
            label = names[int(box.cls.item())]
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = (round(v, 1) for v in box.xyxy[0].tolist())
            print(f"  {label:<10} conf={confidence:.3f}  box=({x1}, {y1}, {x2}, {y2})")

    save_path = root / args.save
    save_path.parent.mkdir(parents=True, exist_ok=True)
    import cv2

    cv2.imwrite(str(save_path), result.plot())
    print(f"Annotated frame saved: {save_path}")

    if args.onnx:
        import onnxruntime

        export_path = model.export(format="onnx", imgsz=detection["image_size"], device=device, half=False)
        print(f"ONNX export: {export_path}")
        session = onnxruntime.InferenceSession(str(export_path), providers=["CPUExecutionProvider"])
        print(f"onnxruntime {onnxruntime.__version__} providers={onnxruntime.get_available_providers()}")
        input_meta = session.get_inputs()[0]
        print(f"ONNX input: {input_meta.name} {input_meta.shape}")

        size = int(input_meta.shape[2])
        blob = cv2.resize(frame, (size, size)).astype(np.float32) / 255.0
        blob = np.transpose(blob[:, :, ::-1], (2, 0, 1))[None]
        started = time.perf_counter()
        outputs = session.run(None, {input_meta.name: blob})
        elapsed = (time.perf_counter() - started) * 1000
        print(f"ONNX Runtime inference: {elapsed:.1f} ms (CPU), {len(outputs)} output tensor(s)")
        print(f"  shapes: {[tuple(o.shape) for o in outputs]}")

    print("Model check passed.")
    return 0


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


if __name__ == "__main__":
    raise SystemExit(main())
