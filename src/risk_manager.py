"""Pre-trade risk engine: position sizing, ATR stops and the two-tier kill switch."""

import math
from dataclasses import dataclass
from datetime import UTC, date, datetime
from enum import Enum

from src.config import RiskConfig
from src.database import KillSwitchStore


class Side(str, Enum):
    LONG = "long"
    SHORT = "short"


@dataclass(frozen=True)
class AccountState:
    equity: float
    peak_equity: float
    day_start_equity: float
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
    def __init__(self, config: RiskConfig, kill_switch_store: KillSwitchStore) -> None:
        self._config = config
        self._store = kill_switch_store
        self._daily_halt_day: date | None = None
        self._daily_halt_reason: str | None = None
        self.daily_halts_tripped = 0

    def stop_price(self, side: Side, entry_price: float, atr_value: float) -> float:
        distance = self._config.atr_stop_multiplier * atr_value
        return entry_price - distance if side is Side.LONG else entry_price + distance

    def kill_switch_reason(self, account: AccountState) -> str | None:
        """Return why trading is halted.

        Max drawdown trips the hard switch, which persists until reset in SQLite. Max daily
        loss halts trading only for the rest of the UTC day.
        """
        day = _utc_day(account.as_of)
        hard_reason = self._store.active_reason()
        if hard_reason is not None:
            return hard_reason
        if not all(
            _is_positive_number(value)
            for value in (account.equity, account.peak_equity, account.day_start_equity)
        ):
            return "invalid account state"

        drawdown = (account.peak_equity - account.equity) / account.peak_equity
        if drawdown >= self._config.max_drawdown:
            reason = f"max drawdown breached: {drawdown:.2%}"
            self._store.trip(reason, account.as_of)
            return reason

        if self._daily_halt_day == day:
            return self._daily_halt_reason
        self._daily_halt_day = None
        self._daily_halt_reason = None

        daily_loss = (account.day_start_equity - account.equity) / account.day_start_equity
        if daily_loss >= self._config.max_daily_loss:
            self._daily_halt_day = day
            self._daily_halt_reason = f"max daily loss breached: {daily_loss:.2%}"
            self.daily_halts_tripped += 1
            return self._daily_halt_reason
        return None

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
