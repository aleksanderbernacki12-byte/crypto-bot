from pathlib import Path

import pytest

from src.config import Settings, load_settings
from src.exchange import create_exchange

SOURCE_DIR = Path(__file__).resolve().parent.parent / "src"
FORBIDDEN_TERMS = (
    "TradingMode",
    "SecretStr",
    "api_key",
    "api_secret",
    "apiKey",
    "set_sandbox_mode",
    "create_order",
    "cancel_order",
    "fetch_balance",
)


def test_risk_values_are_read_from_environment() -> None:
    assert load_settings({"RISK_PER_TRADE": "0.005"}).risk.risk_per_trade == 0.005


def test_blank_risk_values_use_the_defaults() -> None:
    assert load_settings({"RISK_PER_TRADE": ""}).risk.risk_per_trade == 0.0025


def test_settings_hold_only_risk_limits() -> None:
    assert set(Settings.model_fields) == {"risk"}


def test_credentials_in_the_environment_are_ignored() -> None:
    settings = load_settings(
        {"TRADING_MODE": "live", "EXCHANGE_API_KEY": "key", "EXCHANGE_API_SECRET": "secret"}
    )

    assert "key" not in repr(settings) and "secret" not in repr(settings)


def test_exchange_connection_has_no_credentials() -> None:
    exchange = create_exchange("binance")

    assert not exchange.apiKey
    assert not exchange.secret


@pytest.mark.parametrize("keyword", ["api_key", "api_secret", "sandbox"])
def test_exchange_connection_rejects_credentials_and_sandbox(keyword: str) -> None:
    with pytest.raises(TypeError):
        create_exchange("binance", **{keyword: "value"})


@pytest.mark.parametrize("path", sorted(SOURCE_DIR.glob("*.py")), ids=lambda path: path.name)
def test_source_contains_no_live_trading_or_credential_code(path: Path) -> None:
    source = path.read_text()

    assert not [term for term in FORBIDDEN_TERMS if term in source]


@pytest.mark.parametrize("name", ["execution.py", "main.py"])
def test_order_and_main_loop_modules_stay_empty(name: str) -> None:
    assert (SOURCE_DIR / name).read_text() == ""
