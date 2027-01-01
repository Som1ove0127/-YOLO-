"""CPU replay of the calibrated local clip. No server, storage or notifications."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

import cv2

from stove_guard.dataset_integrity import sha256
from stove_guard.detector import DetectorConfig, StoveDetector, Zone
from stove_guard.profiles import FLAME, POT
from stove_guard.sources import FramePacket
from stove_guard.state_machine import RiskStateMachine, Thresholds
from stove_guard.temporal import TemporalFilter


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/evidence/round18/r18s_warm_cpu.json"


def replay(video, reference, key, warm, pot, size, zoom, *, flame_path=None):
    paths = dict(weights=flame_path or FLAME[key], cookware_weights=POT[pot], coco_model="models/pretrained/yolo11n.pt")
    if warm:
        paths["warm_weights"] = FLAME["r13"]
    hashes = {role: sha256(ROOT / path) for role, path in paths.items()}
    config = DetectorConfig(**{role: str(ROOT / path) for role, path in paths.items()},
                            flame_imgsz=size, cookware_imgsz=960, stove_zoom=zoom, conf=.40)
    detector = StoveDetector(config, Zone.from_dict(reference["stove"]), Zone.from_dict(reference["work"]))
    temporal = TemporalFilter(detector)
    machines = {k: RiskStateMachine(Thresholds(2, 5, 8), confirm_clear=.6)
                for k in ("votes_only", "frame_guard")}
    summary = {k: dict(changes=[], max_away=0., pending=0) for k in machines}
    counts = dict(frames=0, frame_flame=0, frame_person=0, flame=0, person=0, pot=0)
    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps < 5 or not cap.isOpened():
            raise ValueError("Cannot sample clip at 5 Hz")
        index = -1
        while cap.grab():
            index += 1
            if index != round(counts["frames"] * fps / 5):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"Decode failed at frame {index}")
            ts = index / fps
            packet = FramePacket(frame, ts, index, meta=dict(source="file", replay_clock=True, position_seconds=ts))
            obs = temporal.process(packet, now=ts)
            if not obs.valid or detector.status()["cookware_error"]:
                raise RuntimeError((index, obs.fault_detail, detector.status()))
            for field in counts:
                counts[field] += 1 if field == "frames" else int(bool(getattr(obs, field)))
            tick = obs.to_tick(ts)
            for mode, machine in machines.items():
                # Both policies consume the same voted observations. Omitting
                # current-frame evidence selects the original decision rules.
                sample = replace(tick, frame_person=None, frame_flame=None) if mode == "votes_only" else tick
                result = machine.update(sample)
                stats = summary[mode]
                stats["pending"] += int(result.clearance_pending)
                stats["max_away"] = max(stats["max_away"], result.elapsed_seconds)
                if result.alert_triggered or result.level_up or result.alert_cleared:
                    stats["changes"].append([round(ts, 3), "clear" if result.alert_cleared else result.level.value])
    finally:
        cap.release()
    if counts["frames"] != 125:
        raise RuntimeError("Incomplete 25-second replay")
    if hashes != {role: sha256(ROOT / path) for role, path in paths.items()}:
        raise RuntimeError("A checkpoint changed during replay")
    return dict(flame=key, warm=warm, cookware=pot, flame_size=size, zoom=zoom,
                sha256=hashes, counts=counts, **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--flame", choices=FLAME, default="r18s")
    parser.add_argument("--pot", choices=POT, default="r15")
    parser.add_argument("--warm", action="store_true", help="Enable the R13 warm second pass")
    parser.add_argument("--no-zoom", action="store_true", help="Disable the stove crop second pass")
    parser.add_argument("--size", type=int, choices=(640, 960), default=960)
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    if sha256(args.video) != reference["video_sha256"]:
        parser.error("Video does not match the calibrated clip")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    report = replay(args.video, reference, args.flame, args.warm, args.pot, args.size, not args.no_zoom)
    print(json.dumps(dict(video_sha256=reference["video_sha256"], sample_hz=5, thresholds=[2, 5, 8],
                          **report), indent=2))


if __name__ == "__main__":
    main()
