"""Minimal WSGI plumbing: request parsing, cookies, routing, static files, server.

No third-party framework is used so the whole system stays installable from the
requirements file and auditable in the thesis appendix.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from email.utils import formatdate
from http.cookies import SimpleCookie
import hashlib
import json
import mimetypes
from pathlib import Path
import re
import logging
import socket
import threading
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import parse_qs, unquote, urlparse
from wsgiref.simple_server import WSGIRequestHandler, WSGIServer, make_server
from socketserver import ThreadingMixIn

SESSION_COOKIE = "sg_session"


class HTTPError(Exception):
    def __init__(self, status: int, message: str = "") -> None:
        super().__init__(message or str(status))
        self.status = status
        self.message = message


@dataclass
class Response:
    status: int = 200
    body: bytes = b""
    content_type: str = "text/html; charset=utf-8"
    headers: list[tuple[str, str]] = field(default_factory=list)

    @classmethod
    def html(cls, body: str, status: int = 200) -> "Response":
        return cls(status=status, body=body.encode("utf-8"))

    @classmethod
    def text(cls, body: str, status: int = 200) -> "Response":
        return cls(status=status, body=body.encode("utf-8"), content_type="text/plain; charset=utf-8")

    @classmethod
    def json(cls, data: Any, status: int = 200) -> "Response":
        if status >= 400 and isinstance(data, dict) and "error" in data:
            data = {**data, "status": status}
        return cls(
            status=status,
            body=json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"),
            content_type="application/json; charset=utf-8",
        )

    @classmethod
    def redirect(cls, location: str, status: int = 303) -> "Response":
        return cls(status=status, body=b"", headers=[("Location", location)])

    @classmethod
    def file(cls, data: bytes, content_type: str, filename: str = "", status: int = 200) -> "Response":
        response = cls(status=status, body=data, content_type=content_type)
        if filename:
            response.headers.append(("Content-Disposition", f'inline; filename="{filename}"'))
        return response

    def with_cookie(self, name: str, value: str, max_age: int = 0, http_only: bool = True) -> "Response":
        parts = [f"{name}={value}", "Path=/", "SameSite=Lax"]
        if max_age:
            parts.append(f"Max-Age={max_age}")
        if max_age == 0 and not value:
            parts.append("Max-Age=0")
        if http_only:
            parts.append("HttpOnly")
        self.headers.append(("Set-Cookie", "; ".join(parts)))
        return self


@dataclass
class Request:
    method: str
    path: str
    query: dict[str, str]
    form: dict[str, Any]
    headers: Mapping[str, str]
    cookies: dict[str, str]
    client: str
    scheme: str = "http"
    host: str = ""
    user: dict[str, Any] | None = None
    session_token: str = ""
    body: bytes = b""

    def param(self, *names: str, default: str = "") -> str:
        for name in names:
            if name in self.form and self.form[name] not in ("", None):
                return str(self.form[name])
            if name in self.query and self.query[name] != "":
                return str(self.query[name])
        return default

    def int_param(self, name: str, default: int = 0) -> int:
        try:
            return int(self.param(name, default=str(default)))
        except (TypeError, ValueError):
            return default

    @property
    def csrf_token(self) -> str:
        if not self.session_token:
            return ""
        return hashlib.sha256(self.session_token.encode("utf-8")).hexdigest()[:24]

    @property
    def is_admin(self) -> bool:
        return bool(self.user and self.user.get("role") == "admin")

    @property
    def base_url(self) -> str:
        return f"{self.scheme}://{self.host}"


Handler = Callable[..., Response]


@dataclass
class Route:
    method: str
    pattern: re.Pattern[str]
    handler: Handler
    public: bool = False
    admin: bool = False


class Router:
    def __init__(self) -> None:
        self.routes: list[Route] = []

    def add(self, method: str, pattern: str, handler: Handler, public: bool = False, admin: bool = False) -> None:
        self.routes.append(Route(method.upper(), re.compile(f"^{pattern}$"), handler, public, admin))

    def match(self, method: str, path: str) -> tuple[Route, re.Match[str]] | None:
        allowed = False
        for route in self.routes:
            match = route.pattern.fullmatch(path)
            if not match:
                continue
            if route.method == method:
                return route, match
            if route.method == "GET" and method == "HEAD":
                return route, match
            allowed = True
        if allowed:
            raise HTTPError(405, "方法不允许")
        return None


class App:
    """Callable WSGI application with session loading and error pages."""

    def __init__(self, router: Router, static_dir: Path, load_user: Callable[[str], dict[str, Any] | None]) -> None:
        self.router = router
        self.static_dir = Path(static_dir)
        self.load_user = load_user
        self._gate = threading.Lock()
        self._active = 0
        self._restoring = False

    def __call__(self, environ: dict[str, Any], start_response: Callable[..., Any]) -> Iterable[bytes]:
        api = unquote(str(environ.get("PATH_INFO") or "")).startswith("/api/")
        try:
            request = self._build_request(environ)
            response = self._guarded_dispatch(request)
        except HTTPError as exc:
            response = self._error_response(exc.status, exc.message, api=api)
        except Exception:
            logging.getLogger(__name__).exception("处理请求失败")
            response = self._error_response(500, "服务器内部错误，请稍后重试", api=api)
        payload = response.body
        start_response(
            f"{response.status} {_reason(response.status)}",
            ([] if response.status == 304 else [("Content-Type", response.content_type), ("Content-Length", str(len(payload)))])
            + [("Cache-Control", "no-store")]
            + response.headers,
        )
        if environ.get("REQUEST_METHOD") == "HEAD":
            return [b""]
        return [payload]

    # ------------------------------------------------------------------ parsing
    def _build_request(self, environ: dict[str, Any]) -> Request:
        try:
            length = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            length = 0
        video_upload = environ.get("PATH_INFO") == "/api/videos/import"
        limit = (256 if video_upload else 16) * 1024 * 1024
        if length < 0 or length > limit:
            raise HTTPError(413, "视频文件请控制在 256 MB 以内" if video_upload else "请求过大，图片文件请控制在 10 MB 以内")
        body = environ["wsgi.input"].read(length) if length > 0 else b""
        method = str(environ.get("REQUEST_METHOD", "GET")).upper()
        raw_path = str(environ.get("PATH_INFO") or "/")
        path = unquote(raw_path) or "/"
        query = {key: values[0] for key, values in parse_qs(str(environ.get("QUERY_STRING") or ""), keep_blank_values=True).items()}
        form: dict[str, Any] = {}
        content_type = str(environ.get("CONTENT_TYPE") or "")
        if body:
            if content_type.startswith("application/json"):
                try:
                    parsed = json.loads(body.decode("utf-8"))
                    if isinstance(parsed, dict):
                        form = parsed
                except (ValueError, UnicodeDecodeError):
                    form = {}
            elif not video_upload:
                form = {key: values[0] for key, values in parse_qs(body.decode("utf-8", "replace"), keep_blank_values=True).items()}
        cookie = SimpleCookie()
        try:
            cookie.load(str(environ.get("HTTP_COOKIE") or ""))
        except Exception:  # noqa: BLE001 - malformed cookie header
            cookie = SimpleCookie()
        cookies = {key: morsel.value for key, morsel in cookie.items()}
        headers = {key[5:].replace("_", "-").title(): value for key, value in environ.items() if key.startswith("HTTP_")}
        scheme = str(environ.get("wsgi.url_scheme") or "http")
        host = str(environ.get("HTTP_HOST") or "127.0.0.1")
        request = Request(
            method=method,
            path=path,
            query=query,
            form=form,
            headers=headers,
            cookies=cookies,
            client=str(environ.get("REMOTE_ADDR") or ""),
            scheme=scheme,
            host=host,
            body=body,
        )
        token = cookies.get(SESSION_COOKIE, "")
        if token:
            request.session_token = token
        return request

    def _guarded_dispatch(self, request: Request) -> Response:
        # Do not let requests authorized against the old database write into a restored one.
        exclusive = request.method == "POST" and request.path == "/settings/restore"
        with self._gate:
            if self._restoring or (exclusive and self._active):
                raise HTTPError(409, "有请求正在处理，请稍后重试。")
            self._active += 1
            self._restoring = exclusive
        try:
            if request.session_token:
                request.user = self.load_user(request.session_token)
            return self._dispatch(request)
        finally:
            with self._gate:
                self._active -= 1
                if exclusive:
                    self._restoring = False

    # ----------------------------------------------------------------- dispatch
    def _dispatch(self, request: Request) -> Response:
        if request.path.startswith("/static/"):
            return self._static(request)
        if request.path == "/healthz":
            return Response.text("ok")
        match = self.router.match(request.method, request.path)
        if match is None:
            raise HTTPError(404, "页面不存在")
        route, groups = match
        if not route.public:
            if request.user is None:
                if request.path.startswith("/api/"):
                    raise HTTPError(401, "登录已过期，请重新登录")
                target = "/login?next=" + request.path
                return Response.redirect(target)
            if route.admin and not request.is_admin:
                raise HTTPError(403, "需要管理员权限")
        if request.method in {"POST", "PUT", "DELETE"} and not route.public:
            token = str(request.form.get("csrf") or request.headers.get("X-Csrf") or "")
            if token != request.csrf_token:
                raise HTTPError(403, "表单校验失败，请刷新页面后重试")
        result = route.handler(request, **groups.groupdict())
        return result if isinstance(result, Response) else Response.json(result)

    def _static(self, request: Request) -> Response:
        relative = request.path[len("/static/") :]
        candidate = (self.static_dir / relative).resolve()
        try:
            candidate.relative_to(self.static_dir.resolve())
        except ValueError:
            raise HTTPError(404, "资源不存在")
        if not candidate.is_file():
            raise HTTPError(404, "资源不存在")
        # Windows file associations may report .js as text/plain, which breaks ES modules.
        content_type = {".js": "text/javascript", ".glb": "model/gltf-binary"}.get(candidate.suffix)
        content_type = content_type or mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
        response = Response.file(candidate.read_bytes(), content_type)
        return response

    def _error_response(self, status: int, message: str, *, api: bool = False) -> Response:
        if api:
            return Response.json({"error": message}, status=status)
        from .html import page

        body = page(
            f"错误 {status}",
            f'<section class="card"><h1>{status}</h1><p>{_escape(message)}</p>'
            f'<p><a class="btn" href="/">返回首页</a></p></section>',
            user=None,
            active="",
        )
        return Response.html(body, status=status)


def _escape(value: str) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


_REASONS = {
    200: "OK",
    303: "See Other",
    304: "Not Modified",
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    409: "Conflict",
    413: "Payload Too Large",
    503: "Service Unavailable",
    500: "Internal Server Error",
}


def _reason(status: int) -> str:
    return _REASONS.get(status, "OK")


class ThreadingWSGIServer(ThreadingMixIn, WSGIServer):
    daemon_threads = True
    # Windows SO_REUSEADDR permits two servers to bind the same address.
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class QuietHandler(WSGIRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature from base class
        return


def serve(app: App, host: str = "127.0.0.1", port: int = 8080) -> ThreadingWSGIServer:
    server = make_server(host, port, app, server_class=ThreadingWSGIServer, handler_class=QuietHandler)
    return server


def run_server(app: App, host: str = "127.0.0.1", port: int = 8080, *,
               before_start: Callable[[], None] | None = None) -> ThreadingWSGIServer:
    # Reserve the address before changing monitoring state. Do not process requests
    # until recovery and optional autostart have both succeeded.
    server = serve(app, host, port)
    try:
        if before_start:
            before_start()
        thread = threading.Thread(target=server.serve_forever, name="web", daemon=True)
        thread.start()
    except BaseException:
        server.server_close()
        raise
    return server
