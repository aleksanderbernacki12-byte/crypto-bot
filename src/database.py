"""SQLite persistence for state that must survive a restart."""

import sqlite3
from datetime import datetime
from pathlib import Path


class KillSwitchStore:
    """Persistent hard kill switch.

    It stays active until cleared with `reset()` or directly in SQLite:
    UPDATE kill_switch SET active = 0, reason = NULL, tripped_at = NULL;
    """

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        with self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS kill_switch (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    active INTEGER NOT NULL,
                    reason TEXT,
                    tripped_at TEXT
                )
                """
            )
            self._connection.execute(
                "INSERT OR IGNORE INTO kill_switch (id, active) VALUES (1, 0)"
            )

    def active_reason(self) -> str | None:
        # An operator may set active = 1 by hand, and that must still halt without a reason.
        row = self._connection.execute(
            "SELECT COALESCE(reason, 'hard kill switch active') FROM kill_switch WHERE active = 1"
        ).fetchone()
        return row[0] if row else None

    def trip(self, reason: str, tripped_at: datetime) -> None:
        with self._connection:
            self._connection.execute(
                "UPDATE kill_switch SET active = 1, reason = ?, tripped_at = ? WHERE active = 0",
                (reason, tripped_at.isoformat()),
            )

    def reset(self) -> None:
        with self._connection:
            self._connection.execute(
                "UPDATE kill_switch SET active = 0, reason = NULL, tripped_at = NULL"
            )

    def close(self) -> None:
        self._connection.close()
