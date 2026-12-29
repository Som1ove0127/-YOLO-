"""Offline, backed-up maintenance for an idle Stove Guard SQLite database."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import sqlite3

from stove_guard.storage import HEALTH_GAP, Storage


def inspect(conn):
    count, samples = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(occurrences),0) FROM camera_health"
    ).fetchone()
    return {"rows": count, "observations": samples}


def compact(storage):
    """Keep the first row id/time, latest detail and last time per continuous run."""
    storage.flush_health()
    with storage.transaction() as conn:
        conn.execute("BEGIN IMMEDIATE")
        before = inspect(conn)
        conn.execute("""
            CREATE TEMP TABLE grouped_health AS
            WITH ordered AS (
                SELECT *, COALESCE(last_seen,ts) AS seen,
                    LAG(kind) OVER w AS previous,
                    LAG(COALESCE(last_seen,ts)) OVER w AS preceding
                FROM camera_health WINDOW w AS (PARTITION BY camera_id ORDER BY id)
            ), marked AS (
                SELECT *, SUM(CASE WHEN kind=previous AND
                    unixepoch(ts)-unixepoch(preceding) BETWEEN 0 AND ?
                    THEN 0 ELSE 1 END)
                    OVER (PARTITION BY camera_id ORDER BY id) AS grp FROM ordered
            )
            SELECT MIN(id) AS first_id, MAX(id) AS last_id, SUM(occurrences) AS samples
            FROM marked GROUP BY camera_id, grp
        """, (HEALTH_GAP,))
        conn.execute("""
            UPDATE camera_health AS h
            SET last_seen=COALESCE(z.last_seen,z.ts), occurrences=g.samples, detail=z.detail
            FROM grouped_health AS g JOIN camera_health AS z ON z.id=g.last_id
            WHERE h.id=g.first_id AND g.first_id!=g.last_id
        """)
        conn.execute("DELETE FROM camera_health WHERE id NOT IN (SELECT first_id FROM grouped_health)")
        conn.execute("DROP TABLE grouped_health")
        after = inspect(conn)
        if before["observations"] != after["observations"] or conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("Health counts or integrity check failed")
    return {"before": before, "after": after}


def maintain(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    folder = path.parent / "backups"
    folder.mkdir(exist_ok=True)
    backup = folder / f"{path.stem}-{datetime.now():%Y%m%d-%H%M%S-%f}.db"
    backup.touch(exist_ok=False)
    source = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    dest = sqlite3.connect(backup)
    try:
        if source.execute("SELECT COUNT(*) FROM events WHERE ended_at IS NULL").fetchone()[0]:
            raise RuntimeError("Stop monitoring before maintenance")
        source.backup(dest)
        if dest.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise RuntimeError("Backup check failed")
    finally:
        dest.close()
        source.close()
    db = Storage(path)
    try:
        report = compact(db)
        report["backup"] = backup.name
        report["events"] = db.query("SELECT source_kind, COUNT(*) AS n FROM events GROUP BY source_kind")
        if report["before"]["rows"] > report["after"]["rows"]:
            db.execute("VACUUM")
        report["integrity"] = db.query_one("PRAGMA integrity_check")
        return report
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--offline", required=True, action="store_true",
                        help="Confirm the console and all writers have stopped")
    print(json.dumps(maintain(parser.parse_args().database.resolve()), indent=2))
