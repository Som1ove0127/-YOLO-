"""Exercise real local inference and reconnects. The HTTP camera is synthetic, bound to loopback only."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time

import cv2
import numpy as np
import torch

from stove_guard.notifier import Notifier
from stove_guard.service import MonitorService
from stove_guard.state_machine import Thresholds
from stove_guard.storage import Storage


def wait_until(predicate, seconds=30):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise TimeoutError(predicate.__doc__ or f"condition at line {predicate.__code__.co_firstlineno}")
        time.sleep(.05)


def check(video: Path, device: str):
    disconnect = threading.Event()
    closing = threading.Event()

    class Feed(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            seq = 0
            try:
                while not closing.is_set() and not disconnect.is_set():
                    image = np.full((270, 480, 3), 92, np.uint8)
                    cv2.circle(image, (50 + (seq * 9) % 375, 125), 42, (180, 220, 180), -1)
                    data = cv2.imencode(".jpg", image)[1].tobytes()
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                    seq += 1
                    closing.wait(.1)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    output = Path(__file__).resolve().parents[1] / "outputs"
    output.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="parallel-monitor-", dir=output))
    db = Storage(folder / "test.db")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Feed)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    service = MonitorService(db, Notifier(db, sound=False), folder, sound=False)
    report = {"scope": "synthetic localhost MJPEG + local file, separate test database, no notification targets",
              "device": device, "samples": []}

    def sample(label):
        state = service.status()
        rows = [{key: c.get(key) for key in ("camera_id", "frames", "state", "reconnects", "running", "replay")}
                for c in state["cameras"]]
        report["samples"].append({"stage": label, "cameras": rows, "monitor": state["monitor"]})
        print(label, rows, flush=True)

    try:
        live = str(db.add_camera(name="Loopback", source=f"http://127.0.0.1:{server.server_port}/stream"))
        cid = db.add_camera(name="Clip", source="fileonce:" + str(video.resolve()))
        db.update_camera(cid, enabled=False)
        service.update_settings({"device": device, "inference_fps": 5, "preview_fps": 5})
        service.start()
        first = service._runtimes[live]
        wait_until(lambda: first.frames >= 5, 60)
        sample("before")
        service.start_replay(cid, compressed=True, thresholds=Thresholds(2, 5, 8))
        replay = service._runtimes[str(cid)]
        wait_until(lambda: replay.frames >= 5, 60)
        for worker in (first, replay):
            info = worker.detector.status()
            assert info["mode"] == "custom" and info["person_backend_loaded"] and info["cookware_backend_loaded"]
            assert not info["error"] and not info["cookware_error"]
        assert first.machine.thresholds.notice_seconds == 60 and replay.machine.thresholds.notice_seconds == 2
        sample("parallel")
        service.control_replay(paused=True)
        time.sleep(.4)
        frozen, before = replay.frames, first.frames
        wait_until(lambda: first.frames > before + 3)
        assert frozen == replay.frames
        sample("paused")
        disconnect.set()
        wait_until(lambda: first.reconnects > 0, 18)
        assert first.latest["state"] == "fault" and replay.frames == frozen
        sample("disconnected")
        disconnect.clear()
        wait_until(lambda: first.latest["state"] not in {"fault", "init"}, 25)
        assert first is service._runtimes[live] and not first.error
        sample("reconnected")
        service.control_replay(paused=False)
        wait_until(lambda: replay.frames > frozen + 2)
        before = first.frames
        service.stop_replay()
        wait_until(lambda: first.frames > before + 2)
        assert first.is_running() and not replay.is_running()
        assert replay.source is replay.detector is replay.temporal is None
        sample("stopped replay")
        service.start_replay(cid, compressed=True)
        replay = service._runtimes[str(cid)]
        wait_until(lambda: replay.frames > 2)
        service.pause_monitor()
        assert not first.is_running() and first.source is first.detector is first.temporal is None
        before = replay.frames
        wait_until(lambda: replay.frames > before + 3)
        sample("stopped monitoring")
        service.stop_replay()
        assert not service.status()["cameras"]
        sample("stopped both")
        if torch.cuda.is_initialized():
            report["final_cuda_allocated_bytes"] = torch.cuda.memory_allocated()
            report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        (folder / "result.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print("PASS", folder, report.get("final_cuda_allocated_bytes"))
    finally:
        closing.set()
        try:
            service.stop()
        finally:
            server.shutdown()
            server.server_close()
            db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="local video of at least 15 seconds")
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    check(args.video, args.device)
