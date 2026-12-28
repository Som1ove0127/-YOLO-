"""Password hashing, sessions and role checks for the local dashboard.

Only the Python standard library is used: PBKDF2-HMAC-SHA256 with a per-user
salt plus opaque session tokens whose SHA-256 digest is what the database
stores, so a stolen database copy does not expose live sessions.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import string
import time
from typing import Any

from .storage import Storage, StorageError, iso, utc_now

PBKDF2_ITERATIONS = 240_000
SALT_BYTES = 16
TOKEN_BYTES = 32
SESSION_TTL_SECONDS = 7 * 24 * 3600
MIN_PASSWORD_LENGTH = 10
MAX_LOGIN_FAILURES = 5
LOGIN_WINDOW_SECONDS = 300.0


class AuthError(ValueError):
    """Raised for invalid credentials, weak passwords or missing permissions."""


def hash_password(password: str, *, salt: bytes | None = None, iterations: int = PBKDF2_ITERATIONS) -> str:
    if not isinstance(password, str) or not password:
        raise AuthError("密码不能为空")
    salt = salt or os.urandom(SALT_BYTES)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time verification; malformed hashes simply fail."""
    if not isinstance(stored, str) or not isinstance(password, str):
        return False
    try:
        algorithm, iterations_text, salt_hex, digest_hex = stored.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iterations_text)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (ValueError, TypeError):
        return False
    if iterations < 1 or not salt or not expected:
        return False
    candidate = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(candidate, expected)


def validate_password_strength(password: str) -> None:
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        raise AuthError(f"密码至少 {MIN_PASSWORD_LENGTH} 位")
    if password.isalpha() or password.isdigit():
        raise AuthError("密码需要同时包含字母和数字")
    if password.strip() != password:
        raise AuthError("密码首尾不能有空白字符")


def _new_bootstrap_password() -> str:
    """Generate a strong first-login password that always passes policy."""
    characters = [
        secrets.choice(string.ascii_letters),
        secrets.choice(string.digits),
        *(secrets.choice(string.ascii_letters + string.digits) for _ in range(14)),
    ]
    secrets.SystemRandom().shuffle(characters)
    return "".join(characters)


def new_session_token() -> str:
    return secrets.token_urlsafe(TOKEN_BYTES)


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthService:
    """Small facade used by the web app, the CLI and the tests."""

    def __init__(self, storage: Storage, *, session_ttl_seconds: float = SESSION_TTL_SECONDS) -> None:
        self.storage = storage
        self.session_ttl_seconds = float(session_ttl_seconds)
        self._failures: dict[str, list[float]] = {}

    # --------------------------------------------------------------- bootstrap
    def ensure_default_admin(self) -> tuple[str, str | None]:
        """Create the first administrator. Returns (username, generated_password|None)."""
        if self.storage.count_users() > 0:
            return "admin", None
        password = os.environ.get("STOVE_GUARD_ADMIN_PASSWORD", "").strip() or _new_bootstrap_password()
        validate_password_strength(password)
        self.storage.create_user(
            username="admin",
            password_hash=hash_password(password),
            role="admin",
            display_name="管理员",
            must_change_password=not os.environ.get("STOVE_GUARD_ADMIN_PASSWORD"),
        )
        return "admin", password

    # -------------------------------------------------------------------- login
    def _check_throttle(self, username: str) -> None:
        now = time.monotonic()
        attempts = [stamp for stamp in self._failures.get(username, []) if now - stamp < LOGIN_WINDOW_SECONDS]
        self._failures[username] = attempts
        if len(attempts) >= MAX_LOGIN_FAILURES:
            raise AuthError("登录失败次数过多，请 5 分钟后再试")

    def login(self, username: str, password: str) -> tuple[dict[str, Any], str]:
        username = (username or "").strip()
        if not username or not password:
            raise AuthError("请输入用户名和密码")
        self._check_throttle(username)
        record = self.storage.get_user_by_username(username)
        if record is None or not verify_password(password, record["password_hash"]):
            self._failures.setdefault(username, []).append(time.monotonic())
            raise AuthError("用户名或密码错误")
        if int(record.get("disabled") or 0):
            raise AuthError("该账号已被禁用")
        token = new_session_token()
        self.storage.create_session(
            token_hash=token_digest(token),
            user_id=int(record["id"]),
            ttl_seconds=self.session_ttl_seconds,
        )
        self.storage.touch_login(int(record["id"]))
        self._failures.pop(username, None)
        return self.public_user(record), token

    def logout(self, token: str | None) -> None:
        if token:
            self.storage.delete_session(token_digest(token))

    def user_for_token(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        record = self.storage.session_user(token_digest(token))
        return self.public_user(record) if record else None

    @staticmethod
    def public_user(record: dict[str, Any]) -> dict[str, Any]:
        """Strip secrets before a user record leaves the backend."""
        return {
            "id": int(record["id"]),
            "username": record["username"],
            "display_name": record.get("display_name", ""),
            "role": record["role"],
            "email": record.get("email", ""),
            "phone": record.get("phone", ""),
            "created_at": record.get("created_at"),
            "last_login_at": record.get("last_login_at"),
            "must_change_password": bool(record.get("must_change_password") or 0),
            "disabled": bool(record.get("disabled") or 0),
        }

    # ----------------------------------------------------------------- accounts
    def create_user(
        self,
        *,
        username: str,
        password: str,
        role: str = "user",
        display_name: str = "",
        email: str = "",
        phone: str = "",
        must_change_password: bool = True,
    ) -> int:
        username = (username or "").strip()
        if not username or not all(char.isalnum() or char in "._-" for char in username):
            raise AuthError("用户名只能包含字母、数字、下划线、点和短横线")
        if len(username) < 3:
            raise AuthError("用户名至少 3 个字符")
        if role not in ("admin", "user"):
            raise AuthError("角色只能是 admin 或 user")
        validate_password_strength(password)
        try:
            return self.storage.create_user(
                username=username,
                password_hash=hash_password(password),
                role=role,
                display_name=display_name,
                email=email,
                phone=phone,
                must_change_password=must_change_password,
            )
        except StorageError as exc:
            raise AuthError(str(exc)) from exc

    def change_password(self, user_id: int, old_password: str, new_password: str) -> None:
        record = self.storage.get_user(user_id)
        if record is None:
            raise AuthError("用户不存在")
        if not verify_password(old_password, record["password_hash"]):
            raise AuthError("原密码不正确")
        validate_password_strength(new_password)
        if old_password == new_password:
            raise AuthError("新密码不能与原密码相同")
        self.storage.update_user(user_id, password_hash=hash_password(new_password), must_change_password=0)

    def reset_password(self, user_id: int, new_password: str) -> None:
        if self.storage.get_user(user_id) is None:
            raise AuthError("用户不存在")
        validate_password_strength(new_password)
        self.storage.update_user(user_id, password_hash=hash_password(new_password), must_change_password=1)

    def set_role(self, user_id: int, role: str) -> None:
        if role not in ("admin", "user"):
            raise AuthError("角色只能是 admin 或 user")
        record = self.storage.get_user(user_id)
        if record is None:
            raise AuthError("用户不存在")
        if record["role"] == "admin" and role != "admin" and self.storage.count_admins() <= 1:
            raise AuthError("至少保留一个可用的管理员账号")
        self.storage.update_user(user_id, role=role)

    def set_disabled(self, user_id: int, disabled: bool) -> None:
        record = self.storage.get_user(user_id)
        if record is None:
            raise AuthError("用户不存在")
        if disabled and record["role"] == "admin" and self.storage.count_admins() <= 1:
            raise AuthError("至少保留一个可用的管理员账号")
        self.storage.update_user(user_id, disabled=int(disabled))

    @staticmethod
    def require_admin(user: dict[str, Any] | None) -> dict[str, Any]:
        if user is None:
            raise AuthError("请先登录")
        if user.get("role") != "admin":
            raise AuthError("需要管理员权限")
        return user

    @staticmethod
    def require_user(user: dict[str, Any] | None) -> dict[str, Any]:
        if user is None:
            raise AuthError("请先登录")
        return user


def now_iso() -> str:
    return iso(utc_now())
