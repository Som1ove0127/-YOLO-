from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml


def _camera_source(value: object) -> int | str:
    if isinstance(value, int):
        return value
    text = str(value)
    return int(text) if text.isdigit() else text


def main() -> int:
    parser = argparse.ArgumentParser(description="Draw and save the stove work-zone polygon from a live camera frame.")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--camera", default=None, help="Override configured camera index or stream URL")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"Configuration file does not exist: {config_path}", file=sys.stderr)
        return 2
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    camera_config = config.get("camera", {})
    source = _camera_source(args.camera if args.camera is not None else camera_config.get("source", 0))
    capture = cv2.VideoCapture(source, cv2.CAP_DSHOW if isinstance(source, int) else cv2.CAP_ANY)
    if not capture.isOpened():
        print(f"Cannot open camera source: {source}", file=sys.stderr)
        return 2

    points: list[tuple[int, int]] = []
    window_name = "Stove zone calibration"

    def on_mouse(event: int, x: int, y: int, _flags: int, _userdata: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)
    print("Click at least three points around the stove and nearby work area.")
    print("Right-click removes the last point. Press Enter to save or Esc to cancel.")
    accepted = False
    frame_size: tuple[int, int] | None = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("Camera stopped returning frames.", file=sys.stderr)
                return 2
            height, width = frame.shape[:2]
            frame_size = (width, height)
            preview = frame.copy()
            if points:
                for point in points:
                    cv2.circle(preview, point, 6, (0, 255, 255), -1)
                if len(points) >= 2:
                    cv2.polylines(preview, [np.asarray(points, dtype=np.int32)], False, (0, 255, 255), 2)
                if len(points) >= 3:
                    cv2.polylines(preview, [np.asarray(points, dtype=np.int32)], True, (0, 220, 0), 2)
            cv2.putText(preview, "Click stove/work zone. Enter=save, Esc=cancel", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.imshow(window_name, preview)
            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                return 1
            if key in (10, 13) and len(points) >= 3:
                accepted = True
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    if not accepted or frame_size is None:
        return 1
    width, height = frame_size
    config["stove_zone"] = {
        "points": [[round(x / width, 6), round(y / height, 6)] for x, y in points]
    }
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"Saved {len(points)} normalized zone points to {config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
