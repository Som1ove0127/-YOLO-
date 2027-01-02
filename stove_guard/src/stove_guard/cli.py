"""stove-guard 命令行入口。

子命令：

* ``serve``     启动本地面板，监测默认待机（默认命令）
* ``demo``      用模拟灶台画面快速验证完整预警链路，并自动打开浏览器
* ``simulate``  无界面跑一遍模拟场景，打印事件结果，可放进自动化验收
* ``selftest``  不依赖摄像头/模型的离线自检
* ``init``      初始化数据库与初始管理员
* ``create-user`` 创建账号
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

from .auth import AuthService
from .notifier import Notifier
from .service import MonitorService, SIMULATION_LIMITS
from .sources import SyntheticSource
from .state_machine import RiskState, RiskStateMachine, Thresholds, Tick, WarningLevel
from .storage import Storage
from .web import create_app, run_server

ZONE_STOVE = [[0.30, 0.38], [0.70, 0.38], [0.70, 0.76], [0.30, 0.76]]
ZONE_WORK = [[0.02, 0.30], [0.98, 0.30], [0.98, 0.98], [0.02, 0.98]]


# --------------------------------------------------------------------- helpers
def _paths(root: str | Path) -> tuple[Path, Path]:
    base = Path(root).expanduser().resolve()
    outputs = base / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    return base, outputs


def _zones() -> tuple[list[list[float]], list[list[float]]]:
    """Default normalised polygons for the bundled synthetic demo kitchen."""
    return [list(point) for point in ZONE_STOVE], [list(point) for point in ZONE_WORK]


def _print_admin(username: str, password: str | None) -> None:
    if password:
        print(f"  初始管理员: {username} / {password}  （自动生成，登录后请立即修改密码）")
    else:
        print(f"  初始管理员: {username}  （密码来自 STOVE_GUARD_ADMIN_PASSWORD）")


def _ensure_default_target(storage: Storage) -> None:
    if storage.list_targets():
        return
    storage.add_target(
        name="本机语音预警",
        channel="local",
        contact="本机扬声器",
        relation="值班人员",
        min_level="notice",
        priority=10,
    )


def _ensure_synthetic_camera(storage: Storage, *, speed: float = 1.0, name: str = "仿真灶台") -> str:
    for camera in storage.list_cameras():
        if str(camera.get("source", "")).lower().startswith("synthetic"):
            return str(camera["id"])
    stove, work = _zones()
    camera_id = storage.add_camera(
        name=name,
        source=f"synthetic:{speed:g}",
        kitchen="仿真厨房",
        location="仿真环境",
        width=640,
        height=480,
        inference_fps=10.0,
        zone_stove=stove,
        zone_work=work,
    )
    print(f"  已创建模拟摄像头 #{camera_id}（synthetic ×{speed:g}）：0s 有人用火 → 3s 离开 → 45s 关火 → 48s 回来")
    return str(camera_id)


def _build(args: argparse.Namespace) -> tuple[Path, Storage, AuthService, Notifier, MonitorService]:
    base, outputs = _paths(args.root)
    storage = Storage(outputs / "stove_guard.db")
    with ExitStack() as rollback:
        rollback.callback(storage.close)
        auth = AuthService(storage)
        notifier = Notifier(storage, sound=not getattr(args, "no_sound", False))
        rollback.callback(notifier.close)
        service = MonitorService(storage, notifier, outputs, sound=not getattr(args, "no_sound", False))
        rollback.pop_all()
    return base, storage, auth, notifier, service


# ------------------------------------------------------------------- commands
def cmd_import_warning(args: argparse.Namespace) -> int:
    """Explicit one-shot import. Normal starts always respect the SQLite settings."""
    from .config import read_warning_settings

    try:
        changes = read_warning_settings(args.path)
        with ExitStack() as cleanup:
            _, storage, _, notifier, service = _build(args)
            cleanup.callback(storage.close)
            cleanup.callback(notifier.close)
            service.update_settings(changes)
            storage.log("settings", "从 YAML 导入预警参数 " + ", ".join(changes))
    except (ValueError, OSError) as exc:
        print(f"导入失败，{exc}", file=sys.stderr)
        return 1
    print("已保存至 SQLite，下次启动生效")
    for key, value in changes.items():
        print(f"  {key} = {value}")
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    base, storage, auth, notifier, service = _build(args)
    username, password = auth.ensure_default_admin()
    _ensure_default_target(storage)
    service.load_settings()
    print("灶台守护初始化完成")
    print(f"  项目目录: {base}")
    print(f"  数据库  : {base / 'outputs' / 'stove_guard.db'}")
    print(f"  截图目录: {base / 'outputs' / 'snapshots'}")
    _print_admin(username, password)
    for table, count in storage.table_counts().items():
        print(f"  {table:<16}{count}")
    notifier.close()
    storage.close()
    return 0


def cmd_create_user(args: argparse.Namespace) -> int:
    _, storage, auth, notifier, _service = _build(args)
    try:
        user_id = auth.create_user(
            username=args.username,
            password=args.password,
            role=args.role,
            display_name=args.name or args.username,
            must_change_password=False,
        )
    except Exception as exc:  # noqa: BLE001 - surface the validation message plainly
        print(f"创建失败：{exc}", file=sys.stderr)
        notifier.close()
        storage.close()
        return 1
    print(f"已创建账号：{args.username}（{args.role}，ID {user_id}）")
    notifier.close()
    storage.close()
    return 0


def _run_console(args: argparse.Namespace, *, demo: bool) -> int:
    with ExitStack() as cleanup:
        return _serve_console(args, demo, cleanup)


def _serve_console(args: argparse.Namespace, demo: bool, cleanup: ExitStack) -> int:
    base, storage, auth, notifier, service = _build(args)
    cleanup.callback(storage.close)
    cleanup.callback(notifier.flush, 5)
    cleanup.callback(service.stop)
    username, password = auth.ensure_default_admin()
    _ensure_default_target(storage)
    if demo:
        _ensure_synthetic_camera(storage, speed=float(getattr(args, "speed", 1.0)))
    app = create_app(storage=storage, service=service, notifier=notifier, auth=auth, root=base)
    autostart = getattr(args, "autostart", False)
    server = run_server(app, args.host, args.port,
                        before_start=lambda: service.prepare_console(autostart))
    cleanup.callback(server.server_close)
    cleanup.callback(server.shutdown)
    url = f"http://{args.host}:{args.port}/"
    print("灶台守护控制台已启动")
    print(f"  数据库  : {base / 'outputs' / 'stove_guard.db'}")
    print(f"  本地访问: {url}")
    _print_admin(username, password)
    print("  监测开关: 默认待机，请登录后进入“监测开关”点击开始；--autostart 可显式自动启动")
    if demo:
        print(f"  仿真源已登记。仿真压缩计时 {SIMULATION_LIMITS.label()}，实时摄像头 {service.thresholds().label()}。")
    if (demo and not args.no_open) or (not demo and getattr(args, "open", False)):
        opener = threading.Timer(1.2, lambda: webbrowser.open(url))
        cleanup.callback(opener.cancel)
        opener.start()
    print("  按 Ctrl+C 退出")
    stop = threading.Event()

    def _shutdown(_signum: int | None = None, _frame: Any = None) -> None:
        stop.set()

    try:
        import signal

        signal.signal(signal.SIGINT, _shutdown)
        signal.signal(signal.SIGTERM, _shutdown)
    except (ImportError, ValueError):
        pass

    deadline = time.time() + float(args.seconds) if getattr(args, "seconds", 0) else None
    try:
        while not stop.is_set():
            if deadline is not None and time.time() >= deadline:
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n正在停止…")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    return _run_console(args, demo=False)


def cmd_demo(args: argparse.Namespace) -> int:
    return _run_console(args, demo=True)


def cmd_simulate(args: argparse.Namespace) -> int:
    base, outputs = _paths(args.root)
    workdir = outputs / "simulate"
    if workdir.exists() and not args.keep:
        shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)
    storage = Storage(workdir / "simulate.db")
    auth = AuthService(storage)
    auth.ensure_default_admin()
    _ensure_default_target(storage)
    notifier = Notifier(storage, sound=not args.mute)
    service = MonitorService(storage, notifier, workdir, sound=not args.mute)
    service.update_settings(
        {
            "inference_fps": 10.0,
            "preview_fps": 10.0,
        }
    )
    _ensure_synthetic_camera(storage, speed=float(args.speed))
    print(f"模拟场景运行 {args.seconds:g} 秒（时间倍率 ×{args.speed:g}）…")
    service.start()
    try:
        time.sleep(max(1.0, float(args.seconds)))
    finally:
        service.stop()
    events = storage.list_events(limit=50)
    events = sorted(events, key=lambda e: int(e["id"]))
    print("\n事件结果")
    if not events:
        print("  没有产生预警事件（检查阈值与时间倍率）")
    for event in events:
        print(
            f"  #{event['id']:<3} 摄像头 {event['camera_id']:<3} 等级 {str(event['peak_level']):<9}"
            f" 触发 {event.get('triggered_at') or '-'} 结束 {event.get('ended_at') or '(仍开启)'}"
            f" 原因 {event.get('end_reason') or '-'}"
        )
    deliveries = storage.deliveries(limit=20)
    ok = sum(1 for row in deliveries if row.get("status") == "sent")
    print(f"\n通知投递 {len(deliveries)} 条，成功 {ok} 条")
    if args.mute:
        print("  （--mute：本地提示音已关闭，因此本机通道会记录为失败，这是预期行为）")
    levels = {str(event["peak_level"]) for event in events}
    event_ok = bool(events) and bool(levels & {"warning", "emergency"})
    notify_ok = args.mute or ok >= 1
    passed = event_ok and notify_ok
    reason = "需要至少一条达到警示/紧急的离人事件，且通知通道至少成功一次"
    print("\nSIMULATE " + ("PASS" if passed else "FAIL") + f"：{reason}")
    storage.close()
    if args.json:
        print(
            json.dumps(
                {"events": len(events), "levels": sorted(levels), "deliveries": len(deliveries), "sent": ok, "passed": passed},
                ensure_ascii=False,
            )
        )
    return 0 if passed else 1


def cmd_selftest(args: argparse.Namespace) -> int:
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))

    tmp = Path(tempfile.mkdtemp(prefix="stove-guard-selftest-"))
    try:
        storage = Storage(tmp / "selftest.db")
        auth = AuthService(storage)
        try:
            auth.create_user(
                username="selftest-admin",
                password="Selftest123",
                role="admin",
                display_name="自检管理员",
                must_change_password=False,
            )
            check("数据库可建表", True)
        except Exception as exc:  # noqa: BLE001
            check("数据库可建表", False, f"{type(exc).__name__}: {exc}")

        user, token = (None, "")
        try:
            user, token = auth.login("selftest-admin", "Selftest123")
            check("账号登录", bool(user and token))
        except Exception as exc:  # noqa: BLE001
            check("账号登录", False, f"{type(exc).__name__}: {exc}")
        try:
            auth.login("selftest-admin", "wrong-password")
            check("错误密码被拒绝", False)
        except Exception:
            check("错误密码被拒绝", True)

        try:
            stove, work = _zones()
            camera_id = storage.add_camera(
                name="自检摄像头",
                source="synthetic",
                kitchen="selftest",
                width=320,
                height=240,
                inference_fps=5,
                zone_stove=stove,
                zone_work=work,
            )
            event_id = storage.open_event(
                source_kind="demo",
                camera_id=str(camera_id),
                started_at="2026-01-01T00:00:00+00:00",
                rule_version="rules-v1",
                model_version="selftest",
                zone_version="zones-v1",
                snapshot_path="",
            )
            storage.mark_event_triggered(event_id, triggered_at="2026-01-01T00:00:05+00:00", level="warning", confidence=0.8)
            storage.ack_event(event_id, user="selftest-admin", note="自检")
            storage.close_event(event_id, ended_at="2026-01-01T00:01:00+00:00", end_reason="selftest")
            event = storage.get_event(event_id)
            summary = storage.summarize_events(
                start="2000-01-01T00:00:00+00:00", end="2100-01-01T00:00:00+00:00", bucket="day"
            )
            check(
                "事件生命周期",
                bool(event and event.get("acked_at") and event.get("ended_at") and summary["totals"]["events"] >= 1),
                f"事件 #{event_id}",
            )
        except Exception as exc:  # noqa: BLE001
            check("事件生命周期", False, f"{type(exc).__name__}: {exc}")

        machine = RiskStateMachine(Thresholds(notice_seconds=3, warning_seconds=6, emergency_seconds=9))
        seen: list[str] = []
        cleared = False
        level_rank = {"none": 0, "notice": 1, "warning": 2, "emergency": 3}
        level_peak = WarningLevel.NONE
        base_ts = 1000.0
        for second in range(0, 15):
            tick = Tick(ts=base_ts + second, flame=True, person=second >= 12)
            result = machine.update(tick)
            seen.append(result.state.value)
            if result.alert_cleared:
                cleared = True
            if level_rank[result.level.value] > level_rank[level_peak.value]:
                level_peak = result.level
        check(
            "状态机升级",
            RiskState.RISK_ALERT.value in seen and level_peak is WarningLevel.EMERGENCY,
            f"状态序列 {seen}",
        )
        check("状态机恢复", cleared, f"恢复信号 {cleared}")

        try:
            import cv2

            source = SyntheticSource(speed=4.0, loop=False)
            source.open()
            packet = source.read()
            jpeg = b""
            if packet is not None:
                ok, buffer = cv2.imencode(".jpg", packet.frame)
                if ok:
                    jpeg = buffer.tobytes()
            check("模拟源出帧", bool(packet is not None and len(jpeg) > 1000), f"{len(jpeg)} 字节")
            source.close()
        except Exception as exc:  # noqa: BLE001
            check("模拟源出帧", False, f"{type(exc).__name__}: {exc}")

        try:
            from .evaluator import EpisodePolicy

            policy = EpisodePolicy()
            check("事件策略可构造", policy.repeat_seconds >= 0)
        except Exception as exc:  # noqa: BLE001
            check("事件策略可构造", False, f"{type(exc).__name__}: {exc}")

        storage.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("灶台守护自检")
    for name, ok, detail in results:
        line = f"  {'PASS' if ok else 'FAIL'}  {name}"
        if detail and not ok:
            line += f"  —— {detail}"
        print(line)
    failed = [name for name, ok, _ in results if not ok]
    print(f"\nSELFTEST {'PASS' if not failed else 'FAIL'}：{len(results) - len(failed)}/{len(results)} 项通过")
    return 0 if not failed else 1


# ----------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stove-guard",
        description="灶台防干烧智能预警系统：本地摄像头监控、离人计时、分级预警与记录。",
    )
    sub = parser.add_subparsers(dest="command")

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--root", default=os.environ.get("STOVE_GUARD_ROOT", "."), help="项目目录（默认当前目录）")
        p.add_argument("--no-sound", action="store_true", help="关闭本地提示音")

    serve = sub.add_parser("serve", help="启动本地面板，监测默认待机")
    add_common(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--autostart", action="store_true", help="启动控制台时同时开始监测（默认待机）")
    serve.add_argument("--seconds", type=float, default=0, help="运行指定秒数后自动退出（0 表示一直运行）")
    serve.add_argument("--open", action="store_true", help="启动后打开浏览器")
    serve.set_defaults(func=cmd_serve)

    demo = sub.add_parser("demo", help="登记仿真源并打开控制台，保留监测设置")
    add_common(demo)
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=8080)
    demo.add_argument("--autostart", action="store_true", help="启动控制台时同时开始分析（默认待机）")
    demo.add_argument("--seconds", type=float, default=0)
    demo.add_argument("--speed", type=float, default=1.0)
    demo.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    demo.set_defaults(func=cmd_demo)

    simulate = sub.add_parser("simulate", help="无界面跑模拟场景并打印事件结果")
    simulate.add_argument("--root", default=os.environ.get("STOVE_GUARD_ROOT", "."))
    simulate.add_argument("--seconds", type=float, default=10.0)
    simulate.add_argument("--speed", type=float, default=8.0)
    simulate.add_argument("--keep", action="store_true", help="保留上次的模拟数据库")
    simulate.add_argument("--json", action="store_true", help="额外输出一行 JSON 结果")
    simulate.add_argument("--mute", action="store_true", help="静音运行（本机提示音通道会记失败）")
    simulate.set_defaults(func=cmd_simulate, no_sound=False)

    selftest = sub.add_parser("selftest", help="离线自检（数据库、登录、状态机、出帧）")
    selftest.set_defaults(func=cmd_selftest)

    warning = sub.add_parser("import-warning", help="停止服务后，从 YAML 的 warning 节导入明确指定的预警参数")
    add_common(warning)
    warning.add_argument("path", type=Path)
    warning.set_defaults(func=cmd_import_warning)

    init = sub.add_parser("init", help="初始化数据库与初始管理员")
    add_common(init)
    init.set_defaults(func=cmd_init)

    create_user = sub.add_parser("create-user", help="创建账号")
    add_common(create_user)
    create_user.add_argument("username")
    create_user.add_argument("--password", default="")
    create_user.add_argument("--role", default="user", choices=["admin", "user"])
    create_user.add_argument("--name", default="")
    create_user.set_defaults(func=cmd_create_user)
    return parser


def main(argv: list[str] | None = None) -> int:
    args_in = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    if not args_in:
        args_in = ["serve"]
    args = parser.parse_args(args_in)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    if getattr(args, "func", None) is cmd_create_user and not args.password:
        args.password = secrets.token_urlsafe(9)
        print(f"未指定密码，已生成：{args.password}")
    try:
        return int(args.func(args))
    except OSError as exc:
        import errno
        if hasattr(args, "port") and (exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) == 10048):
            print(f"启动失败：端口 {args.port} 已被占用，请检查已有服务或更换端口。", file=sys.stderr)
            return 1
        raise


if __name__ == "__main__":
    raise SystemExit(main())
