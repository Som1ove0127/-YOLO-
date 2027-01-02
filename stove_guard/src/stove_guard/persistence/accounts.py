from __future__ import annotations

from datetime import timedelta
import sqlite3
from typing import Any

from .base import Database, ROLES, StorageError
from ..timestamps import iso, utc_now


class Accounts(Database):
    # --------------------------------------------------------------------- users
    def count_users(self) -> int:
        row = self.query_one("SELECT COUNT(*) AS n FROM users")
        return int(row["n"]) if row else 0

    def count_admins(self, *, enabled_only: bool = True) -> int:
        sql = "SELECT COUNT(*) AS n FROM users WHERE role='admin'"
        if enabled_only:
            sql += " AND disabled=0"
        row = self.query_one(sql)
        return int(row["n"]) if row else 0

    def create_user(
        self,
        *,
        username: str,
        password_hash: str,
        role: str = "user",
        display_name: str = "",
        email: str = "",
        phone: str = "",
        must_change_password: bool = False,
    ) -> int:
        if role not in ROLES:
            raise StorageError(f"角色只能是 {'/'.join(ROLES)}")
        now = iso()
        with self.transaction() as conn:
            try:
                cursor = conn.execute(
                    "INSERT INTO users(username, display_name, role, email, phone, password_hash, created_at,"
                    " must_change_password) VALUES(?,?,?,?,?,?,?,?)",
                    (username, display_name, role, email, phone, password_hash, now, int(must_change_password)),
                )
            except sqlite3.IntegrityError as exc:
                raise StorageError(f"用户名已存在：{username}") from exc
            return int(cursor.lastrowid)

    def get_user(self, user_id: int) -> dict[str, Any] | None:
        return self.query_one("SELECT * FROM users WHERE id=?", (user_id,))

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        return self.query_one("SELECT * FROM users WHERE username=?", (username,))

    def list_users(self) -> list[dict[str, Any]]:
        return self.query("SELECT * FROM users ORDER BY role='admin' DESC, id ASC")

    def update_user(self, user_id: int, **fields: Any) -> None:
        allowed = {"display_name", "role", "email", "phone", "password_hash", "disabled", "must_change_password"}
        changes = {key: value for key, value in fields.items() if key in allowed}
        if not changes:
            return
        if "role" in changes and changes["role"] not in ROLES:
            raise StorageError(f"角色只能是 {'/'.join(ROLES)}")
        assignments = ", ".join(f"{key}=?" for key in changes)
        with self.transaction() as conn:
            conn.execute(f"UPDATE users SET {assignments} WHERE id=?", (*changes.values(), user_id))

    def delete_user(self, user_id: int) -> None:
        self.execute("DELETE FROM users WHERE id=?", (user_id,))

    def touch_login(self, user_id: int) -> None:
        self.execute("UPDATE users SET last_login_at=? WHERE id=?", (iso(), user_id))

    # ------------------------------------------------------------------ sessions
    def create_session(self, *, token_hash: str, user_id: int, ttl_seconds: float) -> str:
        now = utc_now()
        expires = iso(now + timedelta(seconds=ttl_seconds))
        self.execute(
            "INSERT OR REPLACE INTO sessions(token_hash, user_id, created_at, expires_at, last_seen_at)"
            " VALUES(?,?,?,?,?)",
            (token_hash, user_id, iso(now), expires, iso(now)),
        )
        return expires

    def session_user(self, token_hash: str) -> dict[str, Any] | None:
        now = iso()
        row = self.query_one(
            "SELECT s.expires_at, u.* FROM sessions s JOIN users u ON u.id=s.user_id"
            " WHERE s.token_hash=? AND s.expires_at>?",
            (token_hash, now),
        )
        if row is None:
            return None
        if int(row.get("disabled", 0)):
            return None
        self.execute("UPDATE sessions SET last_seen_at=? WHERE token_hash=?", (now, token_hash))
        return row

    def delete_session(self, token_hash: str) -> None:
        self.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))

    def purge_expired_sessions(self) -> int:
        cursor = self.execute("DELETE FROM sessions WHERE expires_at<=?", (iso(),))
        return int(cursor.rowcount or 0)
