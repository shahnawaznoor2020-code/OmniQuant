"""Configuration manager for OmniQuant.
Safely loads environment variables with robust fallback values.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger("omniquant.config")

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_PATH if ENV_PATH.exists() else None)


def _read_int(name: str, default: int, minimum: int = 0) -> int:
    """Read a bounded integer setting; malformed values fall back safely."""
    try:
        value = int(os.getenv(name, str(default)))
        if value < minimum:
            raise ValueError(f"must be at least {minimum}")
        return value
    except (TypeError, ValueError) as exc:
        logger.warning("Invalid %s (%s); using default %s", name, exc, default)
        return default


def _read_fraction(name: str, default: float, *, allow_one: bool = True) -> float:
    """Read a finite fraction in [0, 1] (or [0, 1) when allow_one is false)."""
    try:
        value = float(os.getenv(name, str(default)))
        if not 0 <= value <= 1 or (not allow_one and value == 1):
            raise ValueError("must be a fraction in the allowed range")
        return value
    except (TypeError, ValueError) as exc:
        logger.warning("Invalid %s (%s); using default %s", name, exc, default)
        return default


@dataclass(frozen=True)
class Settings:
    # Alpaca Broker
    ALPACA_API_KEY: str = os.getenv("ALPACA_API_KEY", "")
    ALPACA_SECRET_KEY: str = os.getenv("ALPACA_SECRET_KEY", "")
    ALPACA_BASE_URL: str = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

    # Redis Cache & PubSub
    REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT: int = _read_int("REDIS_PORT", 6379, 1)
    REDIS_DB: int = _read_int("REDIS_DB", 0)

    # Database
    SQLITE_DATABASE: str = os.getenv("SQLITE_DATABASE", "omniquant.db")

    # Operational Modes
    TRADING_MODE: str = os.getenv("TRADING_MODE", "paper").lower()
    SIMULATION_MODE: bool = os.getenv("SIMULATION_MODE", "true").lower() in ("true", "1", "yes")

    # Risk Parameters
    MAX_POSITION_PERCENT: float = _read_fraction("MAX_POSITION_PERCENT", 0.25)
    MIN_CASH_PERCENT: float = _read_fraction("MIN_CASH_PERCENT", 0.10)
    SENTIMENT_TTL: int = _read_int("SENTIMENT_TTL", 300, 1)

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

    def __post_init__(self) -> None:
        if self.TRADING_MODE not in {"paper", "simulation"}:
            logger.warning("Unsupported TRADING_MODE; forcing paper mode")
            object.__setattr__(self, "TRADING_MODE", "paper")
        if self.MAX_POSITION_PERCENT + self.MIN_CASH_PERCENT > 1:
            logger.warning("Position and cash limits exceed equity; resetting risk defaults")
            object.__setattr__(self, "MAX_POSITION_PERCENT", 0.25)
            object.__setattr__(self, "MIN_CASH_PERCENT", 0.10)
        if self.LOG_LEVEL not in logging._nameToLevel:
            object.__setattr__(self, "LOG_LEVEL", "INFO")


settings = Settings()
