"""Exercise the selected 25-second local clip on an isolated loopback instance."""
import argparse
import base64
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2

from stove_guard.dataset_integrity import sha256
from stove_guard.web.defense import probe_video, register_video

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/round17"
sys.path.insert(0, str(ROOT / "tests"))
from test_web import site

STOVE = [[.09, .81], [.34, .58], [.63, .60], [.48, .92], [.09, .87]]
WORK = [[.54, .67], [.80, .64], [.82, 1], [.54, 1]]
DIGEST = "540b1b326beca0d6f5c8e41a48ab27f38158e6c49b72d73fa1a943675c53460d"


def exercise(test, video, device, legacy, current=False):
    client, store, service = test["client"], test["storage"], test["service"]
    from stove_guard.profiles import FLAME, POT

    settings = dict(device=device, inference_fps=10, preview_fps=10, stove_zoom=True)
    if legacy:
        settings.update(weights_path=FLAME["v7"], cookware_weights_path=POT["v2"])
    elif not current:
        settings.update(weights_path=FLAME["r13"], cookware_weights_path=POT["r15"])
    service.update_settings(settings)
    directory = test["root"] / "videos"
    directory.mkdir(exist_ok=True)
    local = directory / "copy.mp4"
    shutil.copyfile(video, local)
    cid = register_video(store, local, "Local review", probe_video(local))
    store.update_camera(cid, zone_stove=STOVE, zone_work=WORK, inference_fps=10)
    store.set_settings({"defense_featured_id": cid})
    client.login("admin", "Admin12345")
    pages = {url: client.get(url).status for url in (
        "/", "/monitor", "/defense", "/images", "/models", "/events", "/stats",
        "/cameras", "/settings", "/users", "/account", "/help")}
    assert set(pages.values()) == {200}, pages
    assert "降低阈值的影响" in client.get("/models").text
    assert 'name="emergency" value="8"' in client.get("/defense").text
    cap = cv2.VideoCapture(str(video))
    pictures = []
    for sec in (2, 19):
        cap.set(1, sec * 24)
        ok, frame = cap.read()
        assert ok
        data = base64.b64encode(cv2.imencode(".jpg", frame)[1]).decode()
        result = client.post("/api/detect-image", payload=dict(csrf=client.csrf, image_base64=data))
        assert result.status == 200, result.text[:150]
        item = result.json()
        assert item["image"].startswith("data:image/jpeg;base64,") and not item["warnings"]
        pictures.append({k: item[k] for k in ("flame_model", "cookware_model", "flame", "person", "pot")})
    cap.release()
    print("images", pictures, flush=True)
    if not legacy:
        assert [(p["flame"], p["pot"], p["person"]) for p in pictures] == [
            (True, True, True), (True, True, False)]
    assert not store.list_events()
    expected = ("V7", "V2") if legacy else ("R18S + R13 暖色复查" if current else "R13", "R15")
    assert all((r["flame_model"], r["cookware_model"]) == expected for r in pictures)
    result = client.post("/defense/start", form=dict(csrf=client.csrf, camera=cid, profile="demo",
                                                     notice=2, warning=5, emergency=8))
    assert result.headers.get("location") == "/defense", result.headers
    deadline = time.monotonic() + 110
    details = {}
    while time.monotonic() < deadline:
        c = next(s for s in service.status()["cameras"] if s["camera_id"] == str(cid))
        if c["detector"].get("flame_input_size"):
            details = c["detector"]
        if c.get("playback_ended"):
            break
        if c.get("error"):
            raise RuntimeError(c["error"])
        time.sleep(.1)
    else:
        raise TimeoutError("Replay not finished")
    summary = c["replay_summary"]
    events = store.list_events(limit=20)
    print("summary", summary, len(events), flush=True)
    assert not summary["simulated"] and summary["valid_frames"] == summary["processed_frames"]
    assert len(events) == 1 and len(summary["event_ids"]) == 1
    event = events[0]
    assert set(summary["milestones"]) == {"notice", "warning", "emergency"}
    assert event["source_kind"] == "video" and event["peak_level"] == "emergency"
    assert store.summarize_events(source_kind="live")["totals"]["events"] == 0
    expected_model = ("flame-v7+pot-v2+yolo11n" if legacy else
                      "flame-r18s-960+warm-r13+pot-r15+yolo11n" if current else "flame-r13+pot-r15+yolo11n")
    assert event["model_version"] == expected_model
    if current:
        assert details["flame_input_size"] == 960 and not details["warm_error"]
    assert event["end_reason"] == "video_ended"
    assert (service.snapshot_root / event["snapshot_path"]).is_file()
    assert service.live_jpeg(str(cid))
    assert summary["flame_frames"] > 0 and summary["pot_frames"] > 0 and summary["person_frames"] > 0
    assert client.get("/events/" + str(event["id"])).status == 200
    return dict(pages=pages, device=device, images=pictures, video_sha256=DIGEST, stove=STOVE, work=WORK,
                replay=summary, model=event["model_version"], rule=event["rule_version"],
                end=event["end_reason"], snapshot=True, live_events=0, seconds=[2,5,8],
                last_polled_warm_calls=details.get("warm_calls"), last_polled_warm_hits=details.get("warm_hits"))


if __name__ == "__main__":
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--device", choices=["cpu", "0"], default="cpu")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--legacy", action="store_true")
    choice.add_argument("--current", action="store_true", help="Verify automatic R18S with warm review")
    args = parser.parse_args()
    if sha256(args.video) != DIGEST:
        raise ValueError("Different video. Select matching regions and thresholds first.")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        fixture = site.__wrapped__(Path(tmp))
        try:
            report = exercise(next(fixture), args.video, args.device, args.legacy, args.current)
        finally:
            next(fixture, None)
    name = ("legacy" if args.legacy else "r18s_warm" if args.current else "default") + "_" + args.device + ".json"
    (OUT / name).write_text(json.dumps(report, indent=2), encoding="utf8")
    print("PASS", name)
