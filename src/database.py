"""SQLite persistence for risk state that must survive a restart."""

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path


@dataclass(frozen=True)
class AccountSnapshot:
    high_water_mark: float | None
    daily_open_equity: float
    daily_open_day: date
    daily_halt_reason: str | None


class RiskStateStore:
    """Persistent hard kill switch, high-water mark and daily open equity.

    The hard kill switch stays active until cleared with `reset()`, or directly in SQLite:
    UPDATE kill_switch SET active = 0, reason = NULL, tripped_at = NULL;
    UPDATE account_state SET high_water_mark = NULL;
    Clearing only the flag leaves the old peak in place, so the switch trips again.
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
                """
                CREATE TABLE IF NOT EXISTS account_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    high_water_mark REAL,
                    daily_open_equity REAL NOT NULL,
                    daily_open_day TEXT NOT NULL,
                    daily_halt_reason TEXT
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
            self._connection.execute("UPDATE account_state SET high_water_mark = NULL")

    def load_account_snapshot(self) -> AccountSnapshot | None:
        row = self._connection.execute(
            """
            SELECT high_water_mark, daily_open_equity, daily_open_day, daily_halt_reason
            FROM account_state WHERE id = 1
            """
        ).fetchone()
        if row is None:
            return None
        return AccountSnapshot(row[0], row[1], date.fromisoformat(row[2]), row[3])

    def save_account_snapshot(self, snapshot: AccountSnapshot) -> None:
        with self._connection:
            self._connection.execute(
                """
                INSERT OR REPLACE INTO account_state
                    (id, high_water_mark, daily_open_equity, daily_open_day, daily_halt_reason)
                VALUES (1, ?, ?, ?, ?)
                """,
                (
                    snapshot.high_water_mark,
                    snapshot.daily_open_equity,
                    snapshot.daily_open_day.isoformat(),
                    snapshot.daily_halt_reason,
                ),
            )

    def close(self) -> None:
        self._connection.close()
