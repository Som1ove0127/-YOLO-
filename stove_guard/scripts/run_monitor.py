from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from stove_guard.camera import open_video_capture
from stove_guard.event_log import EventLogger, sound_alert
from stove_guard.inference import detections_from_result, names_by_id, resolve_class_ids
from stove_guard.risk import RiskState, UnattendedFlameMonitor
from stove_guard.scene import SceneAnalyzer, SceneObservation, StoveZone


def _camera_source(value: object) -> int | str:
    if isinstance(value, int):
        return value
    text = str(value)
    return int(text) if text.isdigit() else text


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local visual unattended-flame warning prototype.")
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--camera", default=None, help="Override camera index or stream URL")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_file():
        print(f"Configuration file does not exist: {config_path}", file=sys.stderr)
        return 2
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    zone_points = config.get("stove_zone", {}).get("points", [])
    try:
        zone = StoveZone(tuple((float(point[0]), float(point[1])) for point in zone_points))
    except (TypeError, ValueError, IndexError) as exc:
        print(f"Configure a valid stove-zone polygon first with scripts\\calibrate_zone.py: {exc}", file=sys.stderr)
        return 2

    model_path = Path(config["detection"]["model"])
    if not model_path.is_absolute():
        model_path = config_path.parent.parent / model_path
    if not model_path.is_file():
        print(f"Model weights do not exist: {model_path}", file=sys.stderr)
        return 2
    model = YOLO(str(model_path))
    try:
        class_ids = resolve_class_ids(model.names, config["detection"].get("classes", ["flame", "person"]))
    except ValueError as exc:
        print(f"Cannot start monitor: {exc}", file=sys.stderr)
        return 2
    model_name_map = names_by_id(model.names)

    camera = config.get("camera", {})
    source = _camera_source(args.camera if args.camera is not None else camera.get("source", 0))
    capture = open_video_capture(source)
    if capture is None:
        print(f"Cannot open camera source: {source}", file=sys.stderr)
        return 2
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera.get("width", 1280)))
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera.get("height", 720)))

    detection = config.get("detection", {})
    warning = config.get("warning", {})
    analyzer = SceneAnalyzer(
        zone,
        confidence_threshold=float(detection.get("confidence", 0.25)),
    )
    monitor = UnattendedFlameMonitor(float(warning.get("unattended_seconds", 60)))
    event_log_value = warning.get("event_log", "outputs/events.csv")
    event_log_path = Path(event_log_value)
    if not event_log_path.is_absolute():
        event_log_path = config_path.parent.parent / event_log_path
    event_logger = EventLogger(event_log_path)
    class_filter = [class_ids["flame"], class_ids["person"]]
    window_name = "Stove Guard | q to quit"
    inference_failure_reported = False
    print("Live monitor started. The current output is visual only and does not control the stove.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                print("Camera stopped returning frames. Exiting without treating the scene as safe.", file=sys.stderr)
                return 2
            height, width = frame.shape[:2]
            now = time.monotonic()
            frame_detections = []
            try:
                prediction = model.predict(
                    frame,
                    imgsz=int(detection.get("image_size", 640)),
                    conf=float(detection.get("confidence", 0.25)),
                    classes=class_filter,
                    verbose=False,
                )[0]
                frame_detections = detections_from_result(prediction, model_name_map)
                observations = analyzer.analyze(
                    frame_detections,
                    frame_size=(width, height),
                )
            except Exception as exc:
                if not inference_failure_reported:
                    print(f"Inference unavailable: {exc}", file=sys.stderr)
                inference_failure_reported = True
                observations = None
            else:
                inference_failure_reported = False

            result = monitor.update(
                observations if observations is not None else SceneObservation.unavailable(),
                now,
            )
            event_logger.record(result)
            if result.alert_triggered:
                sound_alert()
                print(f"ALERT: unattended flame timeout reached. Event logged to {event_log_path}", file=sys.stderr)
            polygon = np.asarray(
                [(int(x * width), int(y * height)) for x, y in zone.points],
                dtype=np.int32,
            )
            cv2.polylines(frame, [polygon], True, (0, 220, 0), 2)
            for detection_item in frame_detections:
                x1, y1, x2, y2 = (int(value) for value in detection_item.xyxy)
                box_color = (0, 140, 255) if detection_item.class_name == "flame" else (0, 200, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                label = f"{detection_item.class_name} {detection_item.confidence:.2f}"
                cv2.putText(frame, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)
            if result.state is RiskState.ALERT or (result.state is RiskState.UNKNOWN and result.alert_active):
                color = (0, 0, 255)
                message = (
                    f"ALERT: flame unattended {result.elapsed_seconds:.1f}s"
                    if result.state is RiskState.ALERT
                    else "ALERT ACTIVE - scene unavailable, check camera"
                )
            elif result.state is RiskState.UNATTENDED:
                color = (0, 180, 255)
                message = f"Unattended flame {result.elapsed_seconds:.1f}s"
            elif result.state is RiskState.ATTENDED:
                color = (0, 200, 0)
                message = "Flame detected, person in work zone"
            elif result.state is RiskState.SAFE:
                color = (0, 200, 0)
                message = "No in-zone flame detected"
            else:
                color = (0, 165, 255)
                message = "Scene unknown - check camera/model"
            cv2.rectangle(frame, (0, 0), (width, 42), (20, 20, 20), -1)
            cv2.putText(frame, message, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
