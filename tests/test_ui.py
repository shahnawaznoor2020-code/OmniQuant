"""TC-14 and TC-15: Streamlit Dashboard and Emergency Kill Switch Tests.
Tests:
- TC-14: Dashboard components data query, metrics formatting, and plot structures.
- TC-15: Emergency Kill Switch trigger, database event logging, and order blocking.
"""

import os
import tempfile
import asyncio
from pathlib import Path
import pytest
from src.database import (
    initialize_database,
    record_trade_execution,
    record_telemetry,
    record_risk_event,
    fetch_recent_trades,
    fetch_recent_telemetry,
    set_system_state,
    get_system_state
)
from src.infrastructure.chassis_optimizer import optimize_chassis_layout
from src.infrastructure.graph_router import find_path_bfs, DEFAULT_GATEWAY_NETWORK
from src.ai_models.logic_engine import DeclarativeRuleEngine
from src.engine.main_loop import OmniQuantMasterEngine
from streamlit.testing.v1 import AppTest


def test_tc14_dashboard_data_pipeline():
    """TC-14: Dashboard startup data structures, KPIs, and visualization readiness."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    try:
        initialize_database(db_path)

        # Seed test telemetry
        record_telemetry(
            equity=105200.0,
            cash=82000.0,
            daily_pnl=5200.0,
            active_positions=2,
            bfs_latency_ms=1.4,
            dfs_latency_ms=2.1,
            chassis_score=38.5,
            regime=1,
            sentiment_score=0.75,
            db_path=db_path
        )

        record_trade_execution(
            symbol="AAPL",
            side="BUY",
            quantity=100.0,
            price=182.0,
            order_type="LIMIT",
            strategy="NEURO_FUZZY",
            regime=1,
            sentiment_score=0.75,
            allocation_score=0.20,
            status="FILLED",
            db_path=db_path
        )

        # Fetch for dashboard rendering
        telemetry = fetch_recent_telemetry(limit=10, db_path=db_path)
        trades = fetch_recent_trades(limit=10, db_path=db_path)

        assert len(telemetry) == 1
        assert telemetry[0]["equity"] == 105200.0
        assert len(trades) == 1
        assert trades[0]["symbol"] == "AAPL"

        # Verify infrastructure data components needed for dashboard
        chassis = optimize_chassis_layout(seed=42)
        assert len(chassis["grid"]) == 9
        assert chassis["score"] > 0.0

        bfs = find_path_bfs(DEFAULT_GATEWAY_NETWORK, "CLIENT_GW", "EXCHANGE_CORE")
        assert bfs["found"] is True

    finally:
        if os.path.exists(db_path):
            os.remove(db_path)


def test_tc14_dashboard_app_starts_and_kill_button(monkeypatch, tmp_path):
    """TC-14/15: Render dashboard and verify halt/reset persist from its controls."""
    db_path = tmp_path / "dashboard.db"
    monkeypatch.setenv("SQLITE_DATABASE", str(db_path))
    dashboard_path = Path(__file__).resolve().parents[1] / "src" / "ui" / "dashboard.py"
    app = AppTest.from_file(str(dashboard_path), default_timeout=20).run()
    assert not app.exception, f"Dashboard raised during startup: {app.exception}"
    assert len(app.button) == 1, "Dashboard should expose its emergency halt control"

    app.button[0].click().run()
    assert not app.exception, f"Dashboard failed after emergency halt: {app.exception}"
    assert get_system_state("omniquant:killswitch", db_path=str(db_path)) == "1"
    app.button[0].click().run()
    assert not app.exception, f"Dashboard failed after stop reset: {app.exception}"
    assert get_system_state("omniquant:killswitch", db_path=str(db_path)) == "0"


def test_tc15_emergency_kill_switch():
    """TC-15: Emergency kill switch halts trading, logs event, and blocks incoming orders."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    try:
        initialize_database(db_path)
        rule_engine = DeclarativeRuleEngine()

        # Step 1: Normal order without killswitch
        normal_order = {
            "symbol": "NVDA",
            "side": "BUY",
            "quantity": 10.0,
            "price": 120.0,
            "portfolio_equity": 10000.0,
            "portfolio_cash": 8000.0,
            "current_position_value": 0.0,
            "circuit_breaker_active": False,
            "killswitch_active": False
        }
        res_normal = rule_engine.validate_trade(normal_order)
        assert res_normal["approved"] is True

        # Step 2: Trigger emergency kill switch
        record_risk_event(
            event_type="EMERGENCY_KILLSWITCH_ACTIVATED",
            details="User engaged emergency halt via Streamlit Dashboard.",
            action_taken="HALT_NEW_ORDERS",
            db_path=db_path
        )

        killed_order = dict(normal_order, killswitch_active=True)
        res_killed = rule_engine.validate_trade(killed_order)
        assert res_killed["approved"] is False
        assert any("Emergency Kill Switch" in v for v in res_killed["violations"])

    finally:
        if os.path.exists(db_path):
            os.remove(db_path)


def test_tc15_persisted_emergency_halt_blocks_engine():
    """TC-15: SQLite fallback propagates a dashboard kill flag into the engine."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    try:
        initialize_database(db_path)
        engine = OmniQuantMasterEngine(db_path=db_path, use_simulation=True)
        engine.redis_client = None  # Deterministically exercise the offline fallback.
        set_system_state("omniquant:killswitch", "1", db_path=db_path)
        engine._refresh_killswitch()
        assert engine.killswitch_active is True

        async def _tick():
            return await engine.process_market_tick(
                symbol="AAPL", price=180.0, volume=5000.0, spread=0.015,
                headline="Quarterly results beat expectations"
            )

        result = asyncio.run(_tick())
        assert result["approved"] is False
        assert result["execution"] is None
    finally:
        if os.path.exists(db_path):
            os.remove(db_path)
