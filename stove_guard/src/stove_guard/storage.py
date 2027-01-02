"""Public SQLite facade. All operations share one connection, lock and schema."""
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

    def close(self) -> None:
        with self._lock:
            try:
                self.flush_health()
            finally:
                self._conn.close()
