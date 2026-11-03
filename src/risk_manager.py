"""Pre-trade risk engine: position sizing, ATR stops and the two-tier kill switch."""

import math
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from enum import Enum

from src.config import RiskConfig
from src.database import AccountSnapshot, RiskStateStore


class Side(str, Enum):
    LONG = "long"
    SHORT = "short"


@dataclass(frozen=True)
class AccountState:
    equity: float
    as_of: datetime


@dataclass(frozen=True)
class EntryDecision:
    approved: bool
    quantity: float
    stop_price: float | None
    reason: str


def _is_positive_number(value: float) -> bool:
    return math.isfinite(value) and value > 0


def _rejected(reason: str) -> EntryDecision:
    return EntryDecision(approved=False, quantity=0.0, stop_price=None, reason=reason)


def _utc_day(moment: datetime) -> date:
    if moment.tzinfo is None:
        raise ValueError("account timestamps must be timezone-aware")
    return moment.astimezone(UTC).date()


class RiskManager:
    def __init__(self, config: RiskConfig, state_store: RiskStateStore) -> None:
        self._config = config
        self._store = state_store
        self.daily_halts_tripped = 0

    def stop_price(self, side: Side, entry_price: float, atr_value: float) -> float:
        distance = self._config.atr_stop_multiplier * atr_value
        return entry_price - distance if side is Side.LONG else entry_price + distance

    def kill_switch_reason(self, account: AccountState) -> str | None:
        """Return why trading is halted, tracking the persisted peak and daily open equity.

        Max drawdown trips the hard switch, which persists until reset in SQLite. Max daily
        loss halts trading only for the rest of the UTC day.
        """
        day = _utc_day(account.as_of)
        hard_reason = self._store.active_reason()
        if hard_reason is not None:
            return hard_reason
        if not _is_positive_number(account.equity):
            return "invalid account state"

        snapshot = self._roll_forward(account.equity, day)
        high_water_mark = snapshot.high_water_mark or account.equity
        drawdown = (high_water_mark - account.equity) / high_water_mark
        if drawdown >= self._config.max_drawdown:
            reason = f"max drawdown breached: {drawdown:.2%}"
            self._store.trip(reason, account.as_of)
            return reason

        if snapshot.daily_halt_reason is not None:
            return snapshot.daily_halt_reason
        daily_loss = (snapshot.daily_open_equity - account.equity) / snapshot.daily_open_equity
        if daily_loss >= self._config.max_daily_loss:
            reason = f"max daily loss breached: {daily_loss:.2%}"
            self._store.save_account_snapshot(replace(snapshot, daily_halt_reason=reason))
            self.daily_halts_tripped += 1
            return reason
        return None

    def hard_halt_active(self) -> bool:
        return self._store.active_reason() is not None

    def _roll_forward(self, equity: float, day: date) -> AccountSnapshot:
        stored = self._store.load_account_snapshot()
        if stored is None:
            snapshot = AccountSnapshot(equity, equity, day, None)
        else:
            snapshot = replace(stored, high_water_mark=max(stored.high_water_mark or equity, equity))
            if day > stored.daily_open_day:
                snapshot = replace(
                    snapshot, daily_open_equity=equity, daily_open_day=day, daily_halt_reason=None
                )
        if snapshot != stored:
            self._store.save_account_snapshot(snapshot)
        return snapshot

    def evaluate_entry(
        self, side: Side, entry_price: float, atr_value: float, account: AccountState
    ) -> EntryDecision:
        halt_reason = self.kill_switch_reason(account)
        if halt_reason is not None:
            return _rejected(halt_reason)
        if not (_is_positive_number(entry_price) and _is_positive_number(atr_value)):
            return _rejected("invalid entry price or ATR")

        stop_price = self.stop_price(side, entry_price, atr_value)
        if stop_price <= 0:
            return _rejected("stop price would not be positive")

        risk_budget = account.equity * self._config.risk_per_trade
        risk_sized_quantity = risk_budget / abs(entry_price - stop_price)
        leverage_capped_quantity = account.equity * self._config.max_leverage / entry_price
        return EntryDecision(
            approved=True,
            quantity=min(risk_sized_quantity, leverage_capped_quantity),
            stop_price=stop_price,
            reason="approved",
        )
