"""HTTP routes for the local console: pages plus a small JSON API.

Every page is rendered on the server; the browser only polls ``/api/state`` and
``/api/frame/<id>`` for live updates, which keeps the UI usable on a LAN machine
without internet access.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import html as H
from .accounts import register_accounts
from .analysis import register_analysis
from .cameras import register_cameras
from .defense import register_defense
from .http import Request, Response, Router
from .live_api import register_live_api
from .monitoring import register_monitoring
from .pages import PAGE_KEYS
from .preferences import register_preferences
from .records import _ack_rate, register_records
from .simulation import register_simulation

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Site:
    """Bundle of long-lived objects shared by all request handlers."""

    def __init__(self, storage: Any, service: Any, notifier: Any, auth: Any, root: Path | str) -> None:
        self.storage = storage
        self.service = service
        self.notifier = notifier
        self.auth = auth
        self.root = Path(root).resolve()

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT


def build_router(site: Site) -> Router:
    router = Router()

    def render(
        req: Request,
        active: str,
        title: str,
        body: str,
        *,
        status: int = 200,
        error: str = "",
        flash: str = "",
        refresh: int = 0,
        extra_head: str = "",
    ) -> Response:
        return Response.html(
            H.page(
                title,
                body,
                user=req.user,
                active=PAGE_KEYS.get(req.path, active),
                flash=flash or req.query.get("flash", ""),
                error=error or req.query.get("err", ""),
                csrf=req.csrf_token,
                refresh=refresh,
                extra_head=extra_head,
            ),
            status=status,
        )

    register_accounts(router, site, render)
    register_analysis(router, site, render)
    register_cameras(router, site, render)
    register_preferences(router, site, render)
    register_live_api(router, site, render)
    camera_card = register_monitoring(router, site, render)
    register_defense(router, site, render, camera_card)
    register_simulation(router, site, render)
    register_records(router, site, render)
    return router
