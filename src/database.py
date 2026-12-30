"""Database layer for OmniQuant.
Provides SQLite persistence for trades, telemetry, risk events, and sentiment history.
"""

import sqlite3
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from src.config import settings

logger = logging.getLogger("omniquant.database")


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open a short-lived SQLite connection with safe defaults."""
    path = db_path or settings.SQLITE_DATABASE
    if str(path) != ":memory:":
        Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 10000")
    return conn


def initialize_database(db_path: Optional[str] = None) -> None:
    """Initializes the database schema with parameterized, safe SQL."""
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            # 1. Trade Executions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trade_executions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    price REAL NOT NULL,
                    order_type TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    regime INTEGER,
                    sentiment_score REAL,
                    allocation_score REAL,
                    execution_latency REAL,
                    slippage REAL,
                    status TEXT NOT NULL,
                    broker_order_id TEXT
                )
            """)

            # 2. System Telemetry table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS system_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    equity REAL NOT NULL,
                    cash REAL NOT NULL,
                    daily_pnl REAL,
                    active_positions INTEGER,
                    bfs_latency_ms REAL,
                    dfs_latency_ms REAL,
                    chassis_score REAL,
                    regime INTEGER,
                    sentiment_score REAL,
                    rsi REAL,
                    macd_hist REAL,
                    volatility REAL,
                    allocation_score REAL,
                    liquidity_label TEXT,
                    regime_label TEXT,
                    kill_switch_active INTEGER NOT NULL DEFAULT 0
                )
            """)

            # 3. Risk Events table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS risk_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    symbol TEXT,
                    details TEXT NOT NULL,
                    action_taken TEXT NOT NULL
                )
            """)

            # 4. Sentiment History table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sentiment_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    headline TEXT NOT NULL,
                    sentiment_score REAL NOT NULL,
                    label TEXT NOT NULL,
                    is_stale INTEGER DEFAULT 0
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS infrastructure_tests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    test_name TEXT NOT NULL,
                    result TEXT NOT NULL,
                    latency_ms REAL,
                    details TEXT NOT NULL DEFAULT ''
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS system_state (
                    state_key TEXT PRIMARY KEY,
                    state_value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS historical_market_bars (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    UNIQUE(symbol, timestamp)
                )
            """)

            # Upgrade databases created by earlier OmniQuant versions.
            existing = {row[1] for row in cursor.execute("PRAGMA table_info(system_telemetry)")}
            telemetry_columns = {
                "rsi": "REAL", "macd_hist": "REAL", "volatility": "REAL",
                "allocation_score": "REAL", "liquidity_label": "TEXT",
                "regime_label": "TEXT", "kill_switch_active": "INTEGER NOT NULL DEFAULT 0"
            }
            for name, definition in telemetry_columns.items():
                if name not in existing:
                    cursor.execute(f"ALTER TABLE system_telemetry ADD COLUMN {name} {definition}")
        logger.info("Database initialized successfully at %s", db_path or settings.SQLITE_DATABASE)
    except Exception as exc:
        logger.error("Failed to initialize database: %s", exc)
        raise
    finally:
        conn.close()


def record_trade_execution(
    symbol: str,
    side: str,
    quantity: float,
    price: float,
    order_type: str,
    strategy: str,
    regime: Optional[int] = None,
    sentiment_score: Optional[float] = None,
    allocation_score: Optional[float] = None,
    execution_latency: Optional[float] = 0.0,
    slippage: Optional[float] = 0.0,
    status: str = "FILLED",
    broker_order_id: Optional[str] = None,
    timestamp: Optional[str] = None,
    db_path: Optional[str] = None
) -> int:
    """Records an executed trade using parameterized SQL. Returns inserted row ID."""
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO trade_executions (
                    timestamp, symbol, side, quantity, price, order_type,
                    strategy, regime, sentiment_score, allocation_score,
                    execution_latency, slippage, status, broker_order_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ts, symbol, side, quantity, price, order_type,
                strategy, regime, sentiment_score, allocation_score,
                execution_latency, slippage, status, broker_order_id
            ))
            return cursor.lastrowid
    finally:
        conn.close()


def record_telemetry(
    equity: float,
    cash: float,
    daily_pnl: float = 0.0,
    active_positions: int = 0,
    bfs_latency_ms: float = 0.0,
    dfs_latency_ms: float = 0.0,
    chassis_score: float = 0.0,
    regime: Optional[int] = None,
    sentiment_score: Optional[float] = None,
    rsi: Optional[float] = None,
    macd_hist: Optional[float] = None,
    volatility: Optional[float] = None,
    allocation_score: Optional[float] = None,
    liquidity_label: Optional[str] = None,
    regime_label: Optional[str] = None,
    kill_switch_active: bool = False,
    timestamp: Optional[str] = None,
    db_path: Optional[str] = None
) -> int:
    """Records real-time system performance and telemetry metrics."""
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO system_telemetry (
                    timestamp, equity, cash, daily_pnl, active_positions,
                    bfs_latency_ms, dfs_latency_ms, chassis_score, regime, sentiment_score,
                    rsi, macd_hist, volatility, allocation_score, liquidity_label,
                    regime_label, kill_switch_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                ts, equity, cash, daily_pnl, active_positions,
                bfs_latency_ms, dfs_latency_ms, chassis_score, regime, sentiment_score,
                rsi, macd_hist, volatility, allocation_score, liquidity_label,
                regime_label, int(kill_switch_active)
            ))
            return cursor.lastrowid
    finally:
        conn.close()


def record_risk_event(
    event_type: str,
    details: str,
    action_taken: str,
    symbol: Optional[str] = None,
    timestamp: Optional[str] = None,
    db_path: Optional[str] = None
) -> int:
    """Records a risk violation or circuit breaker event."""
    ts = timestamp or datetime.now(timezone.utc).isoformat()
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO risk_events (
                    timestamp, event_type, symbol, details, action_taken
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                ts, event_type, symbol, details, action_taken
            ))
            return cursor.lastrowid
    finally:
        conn.close()


def set_system_state(state_key: str, state_value: str, db_path: Optional[str] = None) -> None:
    """Persist a small safety/control value for offline operation."""
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute("""
                INSERT INTO system_state (state_key, state_value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(state_key) DO UPDATE SET state_value=excluded.state_value,
                    updated_at=excluded.updated_at
            """, (state_key, str(state_value), datetime.now(timezone.utc).isoformat()))
    finally:
        conn.close()


def get_system_state(state_key: str, default: Optional[str] = None,
                     db_path: Optional[str] = None) -> Optional[str]:
    """Read persisted control state; return default when the key is absent."""
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT state_value FROM system_state WHERE state_key = ?",
                           (state_key,)).fetchone()
        return str(row["state_value"]) if row else default
    finally:
        conn.close()


def record_sentiment_history(headline: str, sentiment_score: float, label: str,
                             is_stale: bool = False, timestamp: Optional[str] = None,
                             db_path: Optional[str] = None) -> int:
    """Persist a sentiment result or stale-cache observation."""
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute("""
                INSERT INTO sentiment_history (timestamp, headline, sentiment_score, label, is_stale)
                VALUES (?, ?, ?, ?, ?)
            """, (timestamp or datetime.now(timezone.utc).isoformat(), headline,
                  float(sentiment_score), label, int(is_stale)))
            return cursor.lastrowid
    finally:
        conn.close()


def fetch_recent_sentiment(limit: int = 100, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieve recent sentiment observations for dashboard charts."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("SELECT * FROM sentiment_history ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows.fetchall()]
    finally:
        conn.close()


def fetch_recent_trades(limit: int = 50, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves recent trades as dictionaries."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM trade_executions ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def fetch_recent_telemetry(limit: int = 100, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieves recent telemetry entries."""
    conn = get_connection(db_path)
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM system_telemetry ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(row) for row in cursor.fetchall()]
    finally:
        conn.close()


def record_market_bar(symbol: str, timestamp: str, open_price: float, high: float,
                      low: float, close: float, volume: float,
                      db_path: Optional[str] = None) -> int:
    """Persist one actual historical OHLCV bar for dashboard trend charts."""
    conn = get_connection(db_path)
    try:
        with conn:
            cursor = conn.execute("""
                INSERT INTO historical_market_bars
                    (timestamp, symbol, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, timestamp) DO UPDATE SET
                    open=excluded.open, high=excluded.high, low=excluded.low,
                    close=excluded.close, volume=excluded.volume
            """, (timestamp, symbol, float(open_price), float(high), float(low),
                  float(close), float(volume)))
            return cursor.lastrowid
    finally:
        conn.close()


def fetch_recent_market_bars(symbol: str, limit: int = 500,
                             db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return chronological OHLCV bars for a symbol's dashboard chart."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute("""
            SELECT timestamp, symbol, open, high, low, close, volume
            FROM historical_market_bars WHERE symbol = ?
            ORDER BY timestamp DESC LIMIT ?
        """, (symbol, limit)).fetchall()
        return [dict(row) for row in reversed(rows)]
    finally:
        conn.close()
