"""视频级评测：在真实视频上按固定帧率抽帧，统计火焰检出的连续性和中断时长。

不依赖任何人工标注，指标定义完全客观：
  检出率   = 检出火焰的采样帧 / 全部采样帧
  最长中断 = 相邻两次检出之间最长的连续未检出时长（秒）——状态机最容易在这里被重置
  首次检出 = 从视频起点到第一次检出火焰的时间

用法：
  python scripts/expand/eval_video.py --flame models/runs/r19_s_640_fz8/weights/best.pt \
      --tag r19_s_640 --videos data/incoming/videos/*.mp4 --fps 2 --seconds 120
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "docs/evidence/r19/video"


def load_frames(video: Path, fps: float, start: float, seconds: float):
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit("打不开视频：%s" % video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / fps)))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    begin = int(start * src_fps)
    end = total if seconds <= 0 else min(total, begin + int(seconds * src_fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, begin)
    frames, idxs = [], []
    idx = begin
    while idx < end:
        # 用 grab 顺序跳过中间帧，避免每帧 seek 重新解码
        while cap.get(cv2.CAP_PROP_POS_FRAMES) < idx:
            if not cap.grab():
                break
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        idxs.append(idx)
        idx += step
    cap.release()
    return frames, idxs, src_fps


def run(video: Path, model, conf: float, fps: float, start: float, seconds: float, imgsz: int):
    frames, idxs, src_fps = load_frames(video, fps, start, seconds)
    if not frames:
        return None
    hits, t0 = [], time.perf_counter()
    results = model.predict(frames, conf=conf, imgsz=imgsz, device=0, verbose=False, batch=8)
    elapsed = time.perf_counter() - t0
    for i, r in enumerate(results):
        hits.append(1 if len(r.boxes) else 0)
    times = [(idx / src_fps) for idx in idxs]
    detected = sum(hits)
    longest, cur = 0.0, 0.0
    for h in hits:
        if h:
            longest = max(longest, cur)
            cur = 0.0
        else:
            cur += 1.0 / fps
    longest = max(longest, cur)
    first = next((t for t, h in zip(times, hits) if h), None)
    return {
        "video": video.name,
        "frames": len(frames),
        "sampled_seconds": round(times[-1] - times[0], 2) if len(times) > 1 else 0,
        "detected_frames": detected,
        "detect_rate": round(detected / len(hits), 4),
        "longest_gap_s": round(longest, 2),
        "first_detect_s": None if first is None else round(first - times[0], 2),
        "infer_seconds": round(elapsed, 1),
        "fps_infer": round(len(frames) / elapsed, 1) if elapsed else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--flame", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=120.0, help="0 表示到视频结尾")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(Path(args.flame) if Path(args.flame).is_absolute() else ROOT / args.flame))
    rows = []
    for v in args.videos:
        path = Path(v) if Path(v).is_absolute() else ROOT / v
        rec = run(path, model, args.conf, args.fps, args.start, args.seconds, args.imgsz)
        if rec is None:
            print("skip %s（抽不到帧）" % path.name)
            continue
        rec["tag"] = args.tag
        rows.append(rec)
        print("%-52s 帧%4d 检出率%.3f 最长中断%.2fs 首检%s" % (
            rec["video"][:52], rec["frames"], rec["detect_rate"], rec["longest_gap_s"],
            rec["first_detect_s"]), flush=True)

    EV.mkdir(parents=True, exist_ok=True)
    out = EV / ("video_%s.json" % args.tag)
    out.write_text(json.dumps({"tag": args.tag, "fps": args.fps, "conf": args.conf,
                               "imgsz": args.imgsz, "rows": rows},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print("[saved] %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
