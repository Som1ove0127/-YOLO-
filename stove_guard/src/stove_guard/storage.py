"""Public SQLite facade. All operations share one connection, lock and schema."""
from .persistence import backups
from .persistence.accounts import Accounts
from .persistence.base import (
    CHANNELS, EVENT_SOURCES, HEALTH_FLUSH, HEALTH_GAP, LEVELS, ROLES, SCHEMA_VERSION,
    StorageError, _SCHEMA,
)
from .persistence.devices import Devices
from .persistence.diagnostics import Diagnostics
from .persistence.events import Events
from .persistence.preferences import Preferences
from .source_kind import source_kind
from .timestamps import iso, parse_iso, stamp, utc_now

__all__ = [
    "Storage", "StorageError", "CHANNELS", "EVENT_SOURCES", "HEALTH_FLUSH", "HEALTH_GAP",
    "LEVELS", "ROLES", "SCHEMA_VERSION", "iso", "parse_iso", "source_kind", "stamp", "utc_now",
]


class Storage(Accounts, Devices, Events, Preferences, Diagnostics):
    """Database.__init__ runs once. Only this facade owns the connection lifecycle."""

    def maintain_database(self, selected: str | None = None) -> str:
        return backups.maintain(self, selected)

    def database_snapshots(self) -> list[tuple[str, str, str]]:
        return backups.snapshots(self)

    def close(self) -> None:
        with self._lock:
            try:
                self.flush_health()
            finally:
                self._conn.close()
