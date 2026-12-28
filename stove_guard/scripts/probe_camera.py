"""摄像头自检：逐个后端、逐个索引尝试打开，并读一帧。

用途：在"你自己的登录会话"里运行，确认摄像头能不能用。
注意：如果这个脚本在 AI 的沙箱账号下运行，看不到摄像头是正常的（Windows 摄像头权限按用户分配）。

用法：
    .venv\\Scripts\\python.exe scripts\\probe_camera.py
    .venv\\Scripts\\python.exe scripts\\probe_camera.py --camera 1
"""

from __future__ import annotations

import argparse
import time

import cv2


def backends() -> list[tuple[str, int]]:
    items = [
        ("DSHOW", getattr(cv2, "CAP_DSHOW", 700)),
        ("MSMF", getattr(cv2, "CAP_MSMF", 1400)),
        ("ANY", getattr(cv2, "CAP_ANY", 0)),
    ]
    return items


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default=None, help="只测这个索引，例如 0")
    parser.add_argument("--max-index", type=int, default=3)
    args = parser.parse_args()

    indices = [int(args.camera)] if args.camera is not None else list(range(args.max_index + 1))
    found = 0

    for name, api in backends():
        for idx in indices:
            t0 = time.time()
            cap = cv2.VideoCapture(idx, api)
            opened = cap.isOpened()
            ok, frame = (False, None)
            if opened:
                for _ in range(3):  # 首帧有时是空的，多读几次
                    ok, frame = cap.read()
                    if ok:
                        break
            cost = time.time() - t0
            shape = None if frame is None else tuple(frame.shape)
            print(f"{name:6s} index={idx} opened={opened} read={ok} shape={shape} {cost:.1f}s")
            cap.release()
            if opened and ok:
                found += 1
                break

    print()
    if found:
        print(f"结果：可用（{found} 个后端成功读到画面）")
        return 0
    print("结果：本会话打不开摄像头。若这是 AI 沙箱账号，属正常；请在你自己登录的桌面会话里重试。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
