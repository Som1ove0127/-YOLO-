from __future__ import annotations

import argparse
import importlib.metadata
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Check project imports, CUDA, and optional camera access.")
    parser.add_argument("--camera", type=int, default=None, help="Optional camera index to probe briefly")
    args = parser.parse_args()

    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    packages = ("torch", "torchvision", "ultralytics", "opencv-python", "numpy", "pandas", "matplotlib", "PyYAML", "onnxruntime", "pytest")
    for package in packages:
        try:
            print(f"{package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"{package}: MISSING")
            return 1

    # PySide6 only backs the optional desktop UI (requirements-ui.txt); it must not fail the core check.
    try:
        print(f"PySide6: {importlib.metadata.version('PySide6')} (optional UI)")
    except importlib.metadata.PackageNotFoundError:
        print("PySide6: not installed (optional UI, install requirements-ui.txt if needed)")

    import torch

    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB")
        tensor = torch.rand((512, 512), device="cuda")
        print(f"CUDA test tensor: {tensor.device}, sum={tensor.sum().item():.2f}")
    else:
        print("CUDA is unavailable. The project can still run on CPU, but training will be slower.")

    if args.camera is not None:
        import cv2

        capture = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        try:
            ok, frame = capture.read()
            if not ok or frame is None:
                print(f"Camera {args.camera}: could not read a frame")
                return 2
            print(f"Camera {args.camera}: frame {frame.shape[1]}x{frame.shape[0]} available")
        finally:
            capture.release()

    print("Environment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
