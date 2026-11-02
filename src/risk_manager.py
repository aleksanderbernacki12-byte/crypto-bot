"""Pre-trade risk engine: position sizing, ATR stops and a latching kill switch."""

import math
from dataclasses import dataclass
from enum import Enum

from src.config import RiskConfig


class Side(str, Enum):
    LONG = "long"
    SHORT = "short"


@dataclass(frozen=True)
class AccountState:
    equity: float
    peak_equity: float
    day_start_equity: float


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


class RiskManager:
    def __init__(self, config: RiskConfig) -> None:
        self._config = config
        self._halt_reason: str | None = None

    def stop_price(self, side: Side, entry_price: float, atr_value: float) -> float:
        distance = self._config.atr_stop_multiplier * atr_value
        return entry_price - distance if side is Side.LONG else entry_price + distance

    def kill_switch_reason(self, account: AccountState) -> str | None:
        """Return why trading is halted. A trip latches until `reset_kill_switch` is called."""
        if self._halt_reason is None:
            self._halt_reason = self._find_breach(account)
        return self._halt_reason

    def reset_kill_switch(self) -> None:
        self._halt_reason = None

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

    def _find_breach(self, account: AccountState) -> str | None:
        if not all(
            _is_positive_number(value)
            for value in (account.equity, account.peak_equity, account.day_start_equity)
        ):
            return "invalid account state"
        drawdown = (account.peak_equity - account.equity) / account.peak_equity
        if drawdown >= self._config.max_drawdown:
            return f"max drawdown breached: {drawdown:.2%}"
        daily_loss = (account.day_start_equity - account.equity) / account.day_start_equity
        if daily_loss >= self._config.max_daily_loss:
            return f"max daily loss breached: {daily_loss:.2%}"
        return None
