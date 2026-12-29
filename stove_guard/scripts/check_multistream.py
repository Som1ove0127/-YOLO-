"""Concurrent file playback through production workers in a disposable database."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import psutil
import torch

from stove_guard.dataset_integrity import sha256
from stove_guard.notifier import Notifier
from stove_guard.service import MonitorService
from stove_guard.storage import Storage

ROOT = Path(__file__).resolve().parents[1]


def run(paths, seconds, cycles):
    process = psutil.Process()
    report = {
        "scope": "Concurrent files, 5 Hz target, no physical cameras. RSS is process-wide, GPU is framework allocation.",
        "inputs": [sha256(p) for p in paths],
        "samples": [],
    }
    folder = Path(tempfile.mkdtemp(dir=ROOT / "outputs", prefix="multi-"))
    store = Storage(folder / "db.sqlite")
    service = MonitorService(store, Notifier(store, sound=False), folder, sound=False)
    try:
        for i, path in enumerate(paths):
            store.add_camera(
                name=f"test{i}",
                source="fileonce:" + str(path.resolve()),
                inference_fps=5,
            )
        service.update_settings(
            {
                "device": "0",
                "inference_fps": 5,
                "preview_fps": 3,
                "flame_heuristic": False,
            }
        )
        for cycle in range(cycles):
            check(service, store, report, process, paths, seconds, cycle)
    finally:
        service.stop()
        store.close()


def check(service, store, report, process, paths, seconds, cycle):
    report["samples"] = []
    report["cycle"] = cycle + 1
    torch.cuda.reset_peak_memory_stats()
    service.start()
    start = time.monotonic()
    process.cpu_percent()
    while True:
        time.sleep(5)
        elapsed = time.monotonic() - start
        cams = service.status()["cameras"]
        sample = {
            "s": round(elapsed, 2),
            "frames": [c["frames"] for c in cams],
            "state": [c["state"] for c in cams],
            "fault": [c.get("fault_kind", "") for c in cams],
            "running": [c["running"] for c in cams],
            "rss_mb": round(process.memory_info().rss / 2**20),
            "cpu_cores": round(process.cpu_percent() / 100, 2),
            "gpu_mb": round(torch.cuda.memory_allocated() / 2**20),
        }
        report["samples"].append(sample)
        print(sample, flush=True)
        if elapsed >= seconds or not all(sample["running"]):
            break
    report["backends"] = [
        [
            c["detector"][key]
            for key in ("mode", "person_backend_loaded", "cookware_backend_loaded")
        ]
        for c in cams
    ]
    report["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    report["health"] = [r["kind"] for r in store.health_logs(limit=500)]
    service.pause()
    report["after_pause"] = {
        "allocated_bytes": torch.cuda.memory_allocated(),
        "reserved_bytes": torch.cuda.memory_reserved(),
        "rss_mb": round(process.memory_info().rss / 2**20),
    }
    report["stopped"] = not any(c["running"] for c in service.status()["cameras"])
    (ROOT / f"outputs/idle_{cycle + 1}.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    assert elapsed >= seconds and len(cams) == len(paths) and report["stopped"]
    assert all(row == ["custom", True, True] for row in report["backends"])
    assert all(
        all(a < b for a, b in zip(old["frames"], new["frames"], strict=True))
        for old, new in zip(report["samples"], report["samples"][1:])
        if old["s"] >= 10
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--seconds", type=int, default=105)
    parser.add_argument("--cycles", type=int, default=1)
    args = parser.parse_args()
    run(args.videos, args.seconds, args.cycles)
