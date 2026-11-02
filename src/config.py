"""Validated application settings loaded from the environment and .env."""

import os
from collections.abc import Mapping
from enum import Enum
from typing import Self

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class TradingMode(str, Enum):
    PAPER = "paper"
    LIVE = "live"


class RiskConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    risk_per_trade: float = Field(default=0.01, gt=0, le=0.10, allow_inf_nan=False)
    atr_stop_multiplier: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    max_leverage: float = Field(default=1.0, gt=0, le=1.0, allow_inf_nan=False)
    max_drawdown: float = Field(default=0.10, gt=0, le=0.10, allow_inf_nan=False)
    max_daily_loss: float = Field(default=0.03, gt=0, lt=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def daily_loss_must_not_exceed_drawdown(self) -> Self:
        if self.max_daily_loss > self.max_drawdown:
            raise ValueError("max_daily_loss must not exceed max_drawdown")
        return self


class BacktestConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    initial_capital: float = Field(default=10_000.0, gt=0, allow_inf_nan=False)
    friction_rate: float = Field(default=0.0015, ge=0, lt=1, allow_inf_nan=False)
    funding_rate_per_bar: float = Field(default=0.0, allow_inf_nan=False)
    atr_period: int = Field(default=14, gt=0)


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    mode: TradingMode = TradingMode.PAPER
    exchange_id: str | None = None
    exchange_api_key: SecretStr | None = None
    exchange_api_secret: SecretStr | None = None
    risk: RiskConfig = RiskConfig()

    @model_validator(mode="after")
    def live_mode_requires_credentials(self) -> Self:
        if self.mode is TradingMode.LIVE and not (
            self.exchange_id and self.exchange_api_key and self.exchange_api_secret
        ):
            raise ValueError("live mode requires exchange id, API key and API secret")
        return self


RISK_VARIABLES = {
    "RISK_PER_TRADE": "risk_per_trade",
    "ATR_STOP_MULTIPLIER": "atr_stop_multiplier",
    "MAX_LEVERAGE": "max_leverage",
    "MAX_DRAWDOWN": "max_drawdown",
    "MAX_DAILY_LOSS": "max_daily_loss",
}

SETTINGS_VARIABLES = {
    "TRADING_MODE": "mode",
    "EXCHANGE_ID": "exchange_id",
    "EXCHANGE_API_KEY": "exchange_api_key",
    "EXCHANGE_API_SECRET": "exchange_api_secret",
}


def _select_present(
    environment: Mapping[str, str | None], variables: Mapping[str, str]
) -> dict[str, str]:
    # Blank values come from an unedited copy of .env.example and must mean "use the default".
    return {
        field: value
        for variable, field in variables.items()
        if (value := environment.get(variable))
    }


def load_settings(environment: Mapping[str, str | None] | None = None) -> Settings:
    """Build settings from the given mapping, or from .env overlaid by the process environment."""
    if environment is None:
        environment = {**dotenv_values(), **os.environ}
    return Settings.model_validate(
        {
            **_select_present(environment, SETTINGS_VARIABLES),
            "risk": _select_present(environment, RISK_VARIABLES),
        }
    )
