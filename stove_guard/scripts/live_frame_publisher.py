"""实时画面发布器：把摄像头的最新一帧写成文件，给"看不到摄像头"的程序用。

背景：Windows 的摄像头权限按用户、按会话分配。AI 工具跑在沙箱账号下，即使有
读文件的权限，也拿不到摄像头设备。这个脚本在你自己的登录会话里运行，把画面落到
磁盘上，任何进程（包括沙箱）只要读文件就能看到当前画面。

输出：
    outputs/live/latest.jpg      最新一帧（覆盖写，不累积）
    outputs/live/latest.json     元信息：时间戳、帧号、分辨率、连续失败次数
    outputs/live/frames/         默认每 30 秒存一张历史帧，便于回看（可用参数关闭）

用法：
    .venv\\Scripts\\python.exe scripts\\live_frame_publisher.py
    .venv\\Scripts\\python.exe scripts\\live_frame_publisher.py --interval 0.2 --snapshot-every 0
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import yaml


def load_camera_source(config_path: Path) -> int | str:
    if not config_path.exists():
        return 0
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return (config.get("camera") or {}).get("source", 0)


def open_capture(source: int | str) -> cv2.VideoCapture:
    for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(source, api)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap
        cap.release()
    raise RuntimeError(f"打不开摄像头/视频源：{source!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--camera", default=None, help="索引或视频路径，覆盖配置")
    parser.add_argument("--interval", type=float, default=0.5, help="写帧间隔秒")
    parser.add_argument("--snapshot-every", type=float, default=30.0, help="每多少秒留一张历史帧，0=不留")
    parser.add_argument("--out", default="outputs/live")
    args = parser.parse_args()

    source: int | str = args.camera if args.camera is not None else load_camera_source(Path(args.config))
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    out_dir = Path(args.out)
    frames_dir = out_dir / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = open_capture(source)
    print(f"已连接：{source!r}，输出目录：{out_dir.resolve()}")
    print("按 Ctrl+C 停止。")

    frame_no = 0
    failures = 0
    last_snapshot = 0.0
    started = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 30:
                    print("连续读取失败，尝试重连……")
                    cap.release()
                    time.sleep(2)
                    cap = open_capture(source)
                    failures = 0
                else:
                    time.sleep(0.1)
                continue

            failures = 0
            frame_no += 1
            now = time.time()

            cv2.imwrite(str(out_dir / "latest.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            meta = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "epoch": round(now, 3),
                "frame_no": frame_no,
                "width": int(frame.shape[1]),
                "height": int(frame.shape[0]),
                "source": str(source),
                "uptime_s": round(now - started, 1),
            }
            (out_dir / "latest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

            if args.snapshot_every > 0 and now - last_snapshot >= args.snapshot_every:
                frames_dir.mkdir(parents=True, exist_ok=True)
                name = datetime.now().strftime("%H%M%S") + f"_{frame_no:06d}.jpg"
                cv2.imwrite(str(frames_dir / name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                last_snapshot = now

            time.sleep(max(args.interval, 0.02))
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        cap.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
