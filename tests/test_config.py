import pytest

from src.config import TradingMode, load_settings


def test_defaults_to_paper_mode() -> None:
    assert load_settings({}).mode is TradingMode.PAPER


def test_live_mode_requires_credentials() -> None:
    with pytest.raises(ValueError):
        load_settings({"TRADING_MODE": "live", "EXCHANGE_ID": "binance"})


def test_api_secret_is_hidden_from_repr() -> None:
    settings = load_settings({"EXCHANGE_API_SECRET": "super-secret-value"})
    assert "super-secret-value" not in repr(settings)
    assert settings.exchange_api_secret is not None
    assert settings.exchange_api_secret.get_secret_value() == "super-secret-value"


def test_risk_values_are_read_from_environment() -> None:
    assert load_settings({"RISK_PER_TRADE": "0.005"}).risk.risk_per_trade == 0.005
