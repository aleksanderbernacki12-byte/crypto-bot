"""Validated application settings loaded from the environment and .env."""

import os
from collections.abc import Mapping
from typing import Self

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, model_validator


class RiskConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    risk_per_trade: float = Field(default=0.0025, gt=0, le=0.10, allow_inf_nan=False)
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
    friction_rate: float = Field(default=0.0010, ge=0, lt=1, allow_inf_nan=False)
    atr_period: int = Field(default=14, gt=0)


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    risk: RiskConfig = RiskConfig()


RISK_VARIABLES = {
    "RISK_PER_TRADE": "risk_per_trade",
    "ATR_STOP_MULTIPLIER": "atr_stop_multiplier",
    "MAX_LEVERAGE": "max_leverage",
    "MAX_DRAWDOWN": "max_drawdown",
    "MAX_DAILY_LOSS": "max_daily_loss",
}


def load_settings(environment: Mapping[str, str | None] | None = None) -> Settings:
    """Build settings from the given mapping, or from .env overlaid by the process environment."""
    if environment is None:
        environment = {**dotenv_values(), **os.environ}
    # Blank values come from an unedited copy of .env.example and must mean "use the default".
    risk = {
        field: value
        for variable, field in RISK_VARIABLES.items()
        if (value := environment.get(variable))
    }
    return Settings.model_validate({"risk": risk})
