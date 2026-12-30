"""TC-11, TC-12, TC-13: Execution and Master Pipeline Integration Tests.
Tests:
- TC-11: Minimax Dark Pool Execution Order Partitioning and Invariant Check
- TC-12: Autonomous Trading Agent Portfolio Risk and Drawdown Scaling
- TC-13: Master Engine Pipeline End-to-End Database Integration
"""

import os
import tempfile
import pytest
import asyncio
from src.execution.dark_pool import DarkPoolMinimaxEngine
from src.execution.alpaca_client import TradingAgent
from src.engine.main_loop import OmniQuantMasterEngine
from src.database import fetch_recent_trades, fetch_recent_telemetry


def test_tc11_minimax_dark_pool():
    """TC-11: Minimax Dark Pool Slicing Invariant sum(slices) == total_shares."""
    engine = DarkPoolMinimaxEngine(max_slices=4)

    test_quantities = [5000, 10000, 1234, 45, 0]

    for total in test_quantities:
        res = engine.schedule_block_execution(total_shares=total)
        schedule = res["slice_schedule"]
        assert sum(schedule) == total, f"Invariant failed for total={total}: sum is {sum(schedule)}"
        assert all(isinstance(s, int) and s >= 0 for s in schedule)
        assert res["strategy"] in ["MINIMAX_OPTIMAL", "EMPTY"]


def test_tc12_portfolio_risk_and_drawdown():
    """TC-12: Trading Agent dynamic position sizing scales down with drawdown."""
    agent = TradingAgent(initial_equity=100000.0, use_simulation=True)

    # 1. Normal state (Drawdown = 0%)
    s_normal = agent.calculate_position_size("AAPL", price=100.0, allocation_weight=0.20)
    assert s_normal["scaling_factor"] == 1.0
    assert s_normal["risk_tier"] == "NORMAL_EQUITY"
    assert s_normal["target_shares"] == 200  # $20,000 / $100

    # 2. Simulate 7% drawdown (Moderate reduction)
    agent.equity = 93000.0
    agent.cash = 93000.0
    s_moderate = agent.calculate_position_size("AAPL", price=100.0, allocation_weight=0.20)
    assert s_moderate["scaling_factor"] == 0.60
    assert s_moderate["risk_tier"] == "MODERATE_REDUCTION"
    assert s_moderate["target_shares"] < s_normal["target_shares"]

    # 3. Simulate 12% drawdown (Severe defense)
    agent.equity = 88000.0
    agent.cash = 88000.0
    s_severe = agent.calculate_position_size("AAPL", price=100.0, allocation_weight=0.20)
    assert s_severe["scaling_factor"] == 0.20
    assert s_severe["risk_tier"] == "SEVERE_DEFENSE"

    # 4. Simulate >15% drawdown (Circuit breaker)
    agent.equity = 84000.0
    agent.cash = 84000.0
    agent.update_portfolio_state({"AAPL": 100.0})
    assert agent.circuit_breaker_active is True

    s_halt = agent.calculate_position_size("AAPL", price=100.0, allocation_weight=0.20)
    assert s_halt["scaling_factor"] == 0.0
    assert s_halt["target_shares"] == 0
    assert s_halt["risk_tier"] == "CIRCUIT_BREAKER_HALT"


def test_tc13_master_pipeline_db_integration():
    """TC-13: Master Engine Async Tick Processing and Database Persistence."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    async def _run_async_test():
        engine = OmniQuantMasterEngine(db_path=db_path, use_simulation=True)

        tick_result = await engine.process_market_tick(
            symbol="AAPL",
            price=180.0,
            volume=5000.0,
            spread=0.015,
            headline="Tech giant posts record quarter with surging profits"
        )

        assert tick_result["symbol"] == "AAPL"
        assert tick_result["rsi"] >= 0.0
        assert tick_result["sentiment_score"] > 0.0
        assert tick_result["portfolio"]["equity"] > 0.0

        # Verify SQLite Trade Executions and Telemetry tables
        trades = fetch_recent_trades(limit=10, db_path=db_path)
        telems = fetch_recent_telemetry(limit=10, db_path=db_path)

        assert len(telems) >= 1
        assert telems[0]["equity"] > 0.0

        # Test Emergency Kill Switch activation
        engine.trigger_killswitch(active=True)
        assert engine.killswitch_active is True

        # Process another tick: should be blocked by rule engine
        tick_killed = await engine.process_market_tick(
            symbol="MSFT",
            price=400.0,
            volume=3000.0,
            spread=0.02,
            headline="Positive market sentiment"
        )
        assert tick_killed["approved"] is False
        assert tick_killed["execution"] is None

    try:
        asyncio.run(_run_async_test())
    finally:
        if os.path.exists(db_path):
            os.remove(db_path)
