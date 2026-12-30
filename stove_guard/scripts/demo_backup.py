"""答辩演示备份：预置一份“可讲解的历史数据”库，防止现场实时演示失败。

它与 `stove_guard demo` 的区别：

* `demo` 起真实合成摄像头、跑真实判定链路，边跑边产生事件；
* 本脚本只写入**明确标注为演示种子**的历史事件、截图与投递记录，重点是把
  总览、事件详情、统计、CSV 导出这些页面填满，便于在没有画面时照常讲。

种子数据不是实验数据，不得用于论文的任何统计与结论；事件备注里会写明
“演示种子（合成，非真实实验）”。默认写到 `outputs/demo_backup/`，与正式
数据隔离。

用法::

    .\\.venv\\Scripts\\python.exe scripts\\demo_backup.py            # 只生成数据
    .\\.venv\\Scripts\\python.exe scripts\\demo_backup.py --serve    # 生成并打开控制台
    .\\.venv\\Scripts\\python.exe scripts\\demo_backup.py --reset --serve --port 8081
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
import webbrowser
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from stove_guard.auth import AuthService  # noqa: E402
from stove_guard.notifier import Notifier  # noqa: E402
from stove_guard.service import MonitorService  # noqa: E402
from stove_guard.storage import Storage, StorageError, iso  # noqa: E402
from stove_guard.web import create_app, run_server  # noqa: E402

STOVE_ZONE = [[0.30, 0.38], [0.70, 0.38], [0.70, 0.76], [0.30, 0.76]]
WORK_ZONE = [[0.02, 0.30], [0.98, 0.30], [0.98, 0.98], [0.02, 0.98]]
ADMIN_USER = "admin"
ADMIN_PASSWORD = "Demo123456"

# (几天前, 时, 分, 等级, 持续秒, 确认延迟秒或 None)
SEEDS = [
    (0, 8, 12, "emergency", 46, 38),
    (0, 12, 40, "warning", 27, 51),
    (0, 18, 5, "notice", 14, None),
    (1, 7, 50, "warning", 31, 66),
    (1, 17, 20, "notice", 12, None),
    (2, 9, 5, "emergency", 58, 24),
    (2, 19, 30, "warning", 33, None),
    (3, 11, 15, "notice", 11, 40),
    (4, 8, 45, "warning", 29, 72),
    (4, 20, 10, "notice", 13, None),
    (5, 12, 5, "emergency", 51, 19),
    (5, 18, 55, "notice", 15, None),
    (6, 9, 35, "warning", 26, 44),
    (6, 19, 15, "notice", 12, None),
]


def _local_midnight(days_ago: int) -> datetime:
    now = datetime.now().astimezone()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight - timedelta(days=days_ago)


def _snapshot(path: Path, camera: str, level: str, moment: datetime) -> None:
    """画一张明确标注“演示截图”的占位图，避免用真实画面冒充证据。"""
    from PIL import Image, ImageDraw, ImageFont

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (640, 360), (38, 32, 28))
    draw = ImageDraw.Draw(image)
    try:
        title = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 34)
        body = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 22)
        small = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 17)
    except OSError:
        title = body = small = ImageFont.load_default()

    draw.rectangle((20, 20, 620, 340), outline=(226, 102, 31), width=3)
    draw.rectangle((80, 210, 560, 300), fill=(70, 52, 40))
    draw.ellipse((270, 190, 370, 260), fill=(224, 126, 40))
    draw.ellipse((285, 200, 355, 245), fill=(255, 196, 92))
    draw.text((36, 34), "演示截图（合成画面，非真实实验）", font=body, fill=(255, 214, 170))
    draw.text((36, 72), f"摄像头：{camera}", font=small, fill=(220, 210, 200))
    draw.text((36, 100), f"等级：{level}", font=title, fill=(255, 138, 76))
    draw.text((36, 306), moment.strftime("%Y-%m-%d %H:%M:%S"), font=small, fill=(200, 190, 180))
    image.save(path, quality=88)


def seed(storage: Storage, root: Path) -> int:
    auth = AuthService(storage)
    try:
        auth.create_user(username=ADMIN_USER, password=ADMIN_PASSWORD, role="admin", display_name="演示管理员")
    except StorageError:
        pass

    target_id = storage.add_target(
        name="本机提示音", channel="local", contact="本机扬声器", min_level="notice", priority=10
    )

    stove = [[float(x), float(y)] for x, y in STOVE_ZONE]
    work = [[float(x), float(y)] for x, y in WORK_ZONE]
    camera_id = storage.add_camera(
        name="厨房主灶（合成）", source="synthetic:1", location="演示厨房", zone_stove=stove, zone_work=work
    )
    backup_camera = storage.add_camera(name="厨房备灶（未接入）", source="0", location="演示厨房")
    storage.update_camera(backup_camera, enabled=0)

    created = 0
    for days_ago, hour, minute, level, duration, ack_delay in SEEDS:
        start = (_local_midnight(days_ago) + timedelta(hours=hour, minutes=minute)).astimezone(timezone.utc)
        trigger = start + timedelta(seconds=8)
        end = trigger + timedelta(seconds=duration)
        stamp = start.strftime("%Y%m%d%H%M%S")
        # 数据库里存的是相对 snapshot_root（即 <root>/snapshots）的路径
        rel = f"{start.year:04d}/{start.month:02d}/{start.day:02d}/cam{camera_id}_{stamp}.jpg"
        _snapshot(root / "snapshots" / rel, "厨房主灶（合成）", level, start)

        event_id = storage.open_event(
            source_kind="demo",
            camera_id=str(camera_id),
            started_at=iso(start),
            rule_version="demo-rules-1",
            model_version="heuristic-flame-v1",
            zone_version="demo-zone-1",
            snapshot_path=rel,
        )
        storage.mark_event_triggered(event_id, triggered_at=iso(trigger), level="notice", confidence=0.62)
        if level in {"warning", "emergency"}:
            storage.escalate_event(event_id, level="warning", confidence=round(0.70 + 0.05 * (created % 3), 2))
        if level == "emergency":
            storage.escalate_event(event_id, level="emergency", confidence=0.86)
        storage.close_event(event_id, ended_at=iso(end), end_reason="cleared: person_back")

        def action(ts: datetime, name: str, detail: str, user: str = "") -> None:
            storage.execute(
                "INSERT INTO event_actions(event_id, ts, action, user_id, detail) VALUES(?,?,?,?,?)",
                (event_id, iso(ts), name, user, detail),
            )

        action(start, "opened", "演示种子：检测到持续明火且作业区无人")
        action(trigger, "triggered", "首次跨过轻提示阈值")
        if level in {"warning", "emergency"}:
            action(trigger + timedelta(seconds=12), "escalated", "升级为警示")
        if level == "emergency":
            action(trigger + timedelta(seconds=24), "escalated", "升级为紧急")
        if ack_delay is not None:
            acked_at = trigger + timedelta(seconds=ack_delay)
            storage.execute(
                "UPDATE events SET acked_at=?, acked_by=?, ack_note=? WHERE id=?",
                (iso(acked_at), "演示管理员", "演示种子：已确认并处理", event_id),
            )
            action(acked_at, "ack", "已查看并确认（演示种子）", "演示管理员")
        action(end, "cleared", "火熄灭，事件关闭")

        for _channel, status in (("local", "sent"), ("local", "sent")):
            storage.execute(
                "INSERT INTO notification_deliveries(event_id, target_id, channel, level, status, error,"
                " attempts, created_at) VALUES(?,?,?,?,?,?,?,?)",
                (event_id, target_id, "local", level, status, "", 1, iso(trigger + timedelta(seconds=1))),
            )
        if created == 4:
            storage.execute(
                "INSERT INTO notification_deliveries(event_id, target_id, channel, level, status, error,"
                " attempts, created_at) VALUES(?,?,?,?,?,?,?,?)",
                (event_id, target_id, "webhook", level, "failed", "演示种子：未配置 webhook 地址", 3,
                 iso(trigger + timedelta(seconds=2))),
            )
        created += 1
    return created


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成答辩演示备份数据并可打开控制台")
    parser.add_argument("--root", default="outputs/demo_backup", help="备份数据目录（默认 outputs/demo_backup）")
    parser.add_argument("--reset", action="store_true", help="删除已有备份后重建")
    parser.add_argument("--serve", action="store_true", help="生成后启动控制台")
    parser.add_argument("--port", type=int, default=8081, help="控制台端口（默认 8081）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_absolute():
        root = (ROOT / root).resolve()
    if args.reset and root.exists():
        import shutil

        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / "snapshots").mkdir(parents=True, exist_ok=True)

    storage = Storage(root / "stove_guard.db")
    existing = storage.count_events()
    created = 0
    if existing == 0:
        created = seed(storage, root)
    print("答辩演示备份数据")
    print(f"  目录    : {root}")
    print(f"  账号    : {ADMIN_USER} / {ADMIN_PASSWORD}")
    print(f"  事件    : {existing if existing else created} 条（全部为演示种子，不是实验数据）")

    if not args.serve:
        print("\n只生成数据。要打开控制台：")
        print(f"  .\\.venv\\Scripts\\python.exe scripts\\demo_backup.py --serve --root {args.root}")
        storage.close()
        return 0

    notifier = Notifier(storage, sound=False)
    service = MonitorService(storage, notifier, root, sound=False)
    # 15 fps 是答辩演示的观感下限：6 fps 时画面像翻页，合成渲染本身只要 1.3 ms/帧。
    service.update_settings({"notice_seconds": 60.0, "warning_seconds": 120.0, "emergency_seconds": 240.0,
                             "inference_fps": 15.0, "preview_fps": 15.0})
    live = True
    try:
        service.start()
    except Exception as exc:  # 没有图形/摄像头依赖时退化为静态页面
        live = False
        print(f"  实时画面不可用（{exc}），仅展示历史页面")

    app = create_app(storage=storage, service=service, notifier=notifier, auth=AuthService(storage), root=root)
    server = run_server(app, args.host, args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"\n控制台已启动：{url}")
    print(f"  登录：{ADMIN_USER} / {ADMIN_PASSWORD}")
    print(f"  实时画面：{'开（合成）' if live else '关（仅历史页面）'}")
    print("  按 Ctrl+C 退出")
    if not args.no_open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    stop = threading.Event()

    def _shutdown(_signum: int | None = None, _frame: object = None) -> None:
        stop.set()

    try:
        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)
    except (ImportError, ValueError):
        pass
    try:
        while not stop.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n正在停止…")
        server.shutdown()
        server.server_close()
        service.stop()
        storage.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
