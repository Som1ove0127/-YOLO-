"""Short local throughput comparison on bundled examples. No training or storage."""
import gc
import json
import math
from pathlib import Path
from statistics import median
import time

import cv2
import numpy as np
import torch

from stove_guard.detector import StoveDetector
from stove_guard.model_runtime import detector_config
from stove_guard.settings import SETTING_DEFAULTS
from stove_guard.profiles import FLAME, U2_RECOVER

ROOT = Path(__file__).resolve().parents[1]


def measure(key, weights, frames, device):
    config = detector_config(dict(SETTING_DEFAULTS, device=device), {"weights": weights}, None, project_root=ROOT)
    if not all(p and Path(p).is_file() for p in (
            config.weights, *config.flame_helpers, config.coco_model, config.cookware_weights)):
        raise FileNotFoundError(key)
    detector = StoveDetector(config)
    times = []
    if device == "0":
        torch.cuda.reset_peak_memory_stats()
    for frame in [frames[0], *frames * 3]:
        start = time.perf_counter()
        result = detector.detect(frame, time.time())
        if device == "0":
            torch.cuda.synchronize()
        times.append(round((time.perf_counter() - start)*1000, 2))
        state = detector.status()
        if result.error or state["error"] or state["cookware_error"] or not (
            state["person_backend_loaded"] and state["cookware_backend_loaded"] and "flame" in state["class_names"]
        ):
            raise RuntimeError((key, result.error, state["error"], state["cookware_error"]))
    cold = times.pop(0)
    return dict(profile=key, first_ms=cold, times_ms=times, median_ms=round(median(times),2),
                p95_ms=sorted(times)[math.ceil(.95*len(times))-1],
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20) if device=="0" else None)


if __name__ == "__main__":
    paths = sorted((ROOT / "examples/images").rglob("*.jpg"))
    frames = [cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR) for p in paths]
    device = "0" if torch.cuda.is_available() else "cpu"
    print(json.dumps(dict(device=torch.cuda.get_device_name() if device=="0" else device,
                          examples=[p.name for p in paths])))
    for key, weights in (("quad_p","@quad_p"), ("em_tta","@em_tta"), ("single",FLAME[U2_RECOVER])):
        print(json.dumps(measure(key, weights, frames, device)), flush=True)
        gc.collect()
        if device == "0":
            torch.cuda.empty_cache()
