"""Open the existing local preview or start it in standby without resetting settings."""

import argparse
import http.client
import webbrowser
from pathlib import Path

from stove_guard.cli import main as cli

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "handoff-preview"
HOST = "127.0.0.1"
PORT = 8765


def existing():
    conn = http.client.HTTPConnection(HOST, PORT, timeout=3)
    try:
        conn.request("GET", "/login")
        response = conn.getresponse()
        page = response.read(200000).decode("utf8", "replace")
        if (
            response.status != 200
            or "灶台守护" not in page
            or 'action="/login"' not in page
        ):
            raise RuntimeError("8765 已被其他服务占用，请检查端口。")
        return True
    except ConnectionRefusedError:
        return False
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    running = existing()
    if args.check:
        print("running" if running else "available")
        return 0
    if running:
        webbrowser.open(f"http://{HOST}:{PORT}/")
        return 0
    initialized = (ROOT / "outputs/stove_guard.db").is_file()
    command = ["serve", "--open"] if initialized else ["demo"]
    return cli(
        [
            *command,
            "--root",
            str(ROOT),
            "--host",
            HOST,
            "--port",
            str(PORT),
            "--no-sound",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
