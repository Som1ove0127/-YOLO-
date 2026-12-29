"""Offline replay through the service, with isolated storage and no delivery targets."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from train_refinement import ROOT, read

from stove_guard.dataset_integrity import sha256
from stove_guard.notifier import Notifier
from stove_guard.service import MonitorService
from stove_guard.state_machine import Thresholds
from stove_guard.storage import Storage

STOVE = [[0.57, 0.43], [0.88, 0.43], [0.88, 0.82], [0.57, 0.82]]
WORK = [[0.28, 0.74], [0.74, 0.74], [0.84, 1], [0.28, 1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--zoom", action="store_true")
    args = parser.parse_args()
    path = args.video.resolve()
    digest = sha256(path)
    if (
        digest
        != read(ROOT / "docs/evidence/local_video_review.json")["inference"][
            "monitor_47s_recognition"
        ]["video_sha256"]
    ):
        raise ValueError(path)
    out = Path(tempfile.mkdtemp(prefix="pipeline-", dir=ROOT / "outputs"))
    store = Storage(out / "check.db")
    cid = store.add_camera(
        name="Local replay",
        source="fileonce:" + str(path),
        zone_stove=STOVE,
        zone_work=WORK,
    )
    store.update_camera(cid, enabled=False)
    service = MonitorService(store, Notifier(store, sound=False), out, sound=False)
    service.update_settings(
        {"device": "0", "inference_fps": 5, "preview_fps": 5, "flame_heuristic": False, "stove_zoom":args.zoom}
    )
    report = {
        "video_sha256": digest,
        "stove": STOVE,
        "zoom":args.zoom,
        "work": WORK,
        "thresholds": [2, 4, 6],
        "scope": "Edited CCTV, media clock; no dry-burn or actual departure ground truth. Isolated storage, notifications offline.",
        "observations": [],
    }
    try:
        service.start_replay(
            cid,
            compressed=True,
            thresholds=Thresholds(
                notice_seconds=2, warning_seconds=4, emergency_seconds=6
            ),
            start_seconds=96,
        )
        deadline = time.monotonic() + 72
        last = 0
        while time.monotonic() < deadline:
            time.sleep(0.04)
            c = service.status()["cameras"][0]
            if not c["running"]:
                raise RuntimeError(c.get("error") or "stopped")
            if c["frames"] == last:
                continue
            last = c["frames"]
            ts = c["source_meta"]["position_seconds"]
            if (
                c.get("simulated")
                or c["detector"]["mode"] != "custom"
                or not c["detector"]["person_backend_loaded"]
                or not c["detector"]["cookware_backend_loaded"]
            ):
                raise ValueError(c["detector"])
            report["observations"].append(
                [
                    ts,
                    c["state"],
                    c["level"],
                    c["flame"],
                    c["person"],
                    c["pot"],
                    c["elapsed_seconds"],
                ]
            )
            if (
                c["level"] == "emergency"
                and c.get("event_id")
                and not report.get("ack")
            ):
                service.acknowledge(c["event_id"], "offline-check")
                report["ack"] = ts
            if ts >= 97 and "controls" not in report:
                service.control_replay(paused=True)
                time.sleep(.35)
                frozen = service.status()["cameras"][0]
                service.control_replay(speed=.5)
                time.sleep(.6)
                paused = service.status()["cameras"][0]
                assert frozen["frames"] == paused["frames"] and paused["playback_paused"]
                assert paused["source_meta"]["speed"] == .5
                service.control_replay(paused=False)
                report["controls"] = {"paused_frames": paused["frames"], "speed": .5}
            if ts >= 98 and not report.get("resumed"):
                assert not c["playback_paused"] and c["source_meta"]["speed"] == .5
                service.control_replay(speed=1)
                report["resumed"] = ts
            if ts >= 119:
                break
        report["summary"] = c.get("replay_summary")
        report["review"] = {key: c["detector"][key] for key in ("zoom_calls","blue_calls","zoom_errors","blue_failed")}
        report["weights"] = {
            k: sha256(Path(c["detector"][k]))
            for k in ("weights", "cookware_weights", "coco_model")
        }
        report["events"] = []
        for e in store.list_events(limit=100):
            report["events"].append(
                {
                    "id": e["id"],
                    "source_kind": e["source_kind"],
                    "peak": e["peak_level"],
                    "acked": bool(e["acked_at"]),
                    "snapshot": bool(
                        e["snapshot_path"]
                        and (service.snapshot_root / e["snapshot_path"]).is_file()
                    ),
                    "end": e["end_reason"],
                    "actions": [a["action"] for a in store.event_actions(e["id"])],
                }
            )
        (ROOT / ("outputs/replay_zoom.json" if args.zoom else "outputs/replay_check.json")).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        assert ts >= 119 and len(report["events"]) == 1
        event = report["events"][0]
        assert event["source_kind"] == "video"
        assert store.summarize_events(source_kind="live")["totals"]["events"] == 0
        assert store.summarize_events(source_kind="video")["totals"]["events"] == 1
        assert (
            event["snapshot"]
            and event["acked"]
            and event["end"].startswith("cleared:")
            and event["peak"] == "emergency"
        )
        assert {"notice", "warning", "emergency"} <= {
            row[2] for row in report["observations"]
        }
        print(report["summary"], report["events"])
    finally:
        service.stop()
        store.close()


if __name__ == "__main__":
    main()
