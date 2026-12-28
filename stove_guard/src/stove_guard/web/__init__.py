"""Web application factory.

``create_app`` wires storage, service, notifier and auth into a WSGI callable.
Keeping this wiring here (instead of in ``cli.py``) makes the app easy to start
from tests and from the demo script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .http import App, run_server, serve
from .routes import Site, build_router

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(*, storage: Any, service: Any, notifier: Any, auth: Any, root: Path | str) -> App:
    site = Site(storage=storage, service=service, notifier=notifier, auth=auth, root=root)
    router = build_router(site)
    return App(router, STATIC_DIR, load_user=lambda token: auth.user_for_token(token))


__all__ = ["create_app", "run_server", "serve", "STATIC_DIR"]
