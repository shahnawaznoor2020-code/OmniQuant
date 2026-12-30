"""TC-01, TC-02, TC-03 and Database persistence tests for Infrastructure modules."""

import pytest
import os
import tempfile
from src.infrastructure.graph_router import (
    find_path_bfs,
    find_path_dfs,
    DEFAULT_GATEWAY_NETWORK
)
from src.infrastructure.chassis_optimizer import (
    optimize_chassis_layout,
    evaluate_chassis_cost,
    slot_to_coordinates,
    manhattan_distance
)
from src.database import (
    initialize_database,
    record_trade_execution,
    record_telemetry,
    record_risk_event,
    fetch_recent_trades,
    fetch_recent_telemetry
)


def test_tc01_bfs_routing():
    """TC-01: BFS Payment Gateway Router minimum-hop path verification."""
    result = find_path_bfs(DEFAULT_GATEWAY_NETWORK, "CLIENT_GW", "EXCHANGE_CORE")
    
    assert result["found"] is True, "BFS should find a valid path to EXCHANGE_CORE"
    assert result["path"][0] == "CLIENT_GW"
    assert result["path"][-1] == "EXCHANGE_CORE"
    # Minimum hop route is CLIENT_GW -> NYC_EDGE -> EQUINIX_NY4 -> EXCHANGE_CORE (3 hops)
    assert result["hop_count"] == 3, f"Expected 3 hops, got {result['hop_count']}"
    assert result["latency_ms"] > 0.0, "Latency must be strictly positive"

    # Test unreachable destination
    unreachable = find_path_bfs(DEFAULT_GATEWAY_NETWORK, "CLIENT_GW", "ISOLATED_NODE")
    assert unreachable["found"] is False
    assert unreachable["path"] == []


def test_tc02_dfs_routing():
    """TC-02: DFS Payment Gateway Router path exploration and cycle freedom."""
    result = find_path_dfs(DEFAULT_GATEWAY_NETWORK, "CLIENT_GW", "CLEARING_HOUSE")
    
    assert result["found"] is True, "DFS should reach CLEARING_HOUSE"
    assert result["path"][0] == "CLIENT_GW"
    assert result["path"][-1] == "CLEARING_HOUSE"
    assert len(set(result["path"])) == len(result["path"]), "DFS path must contain no repeated nodes (cycle-free)"
    assert result["latency_ms"] > 0.0

    # Same source and target
    same_node = find_path_dfs(DEFAULT_GATEWAY_NETWORK, "NYC_EDGE", "NYC_EDGE")
    assert same_node["found"] is True
    assert same_node["hop_count"] == 0


def test_tc03_chassis_optimizer():
    """TC-03: 3x3 Server-Chassis State-Space Layout Optimizer verification."""
    # Ensure center coordinates conversion
    assert slot_to_coordinates(4) == (1, 1), "Slot 4 must map to center (1, 1)"
    assert manhattan_distance((1, 1), (0, 0)) == 2

    res = optimize_chassis_layout(seed=123, max_iterations=800)
    
    assert len(res["grid"]) == 9, "Chassis grid must retain 9 blades"
    assert res["score"] <= res["initial_score"], "Optimized score must be equal or lower (better)"
    assert res["average_latency"] > 0.0
    
    # Check that highest-traffic blade is close to the center
    center_blade = res["grid"][4]
    assert center_blade["traffic_weight"] >= 8.0, "Center slot [1][1] should host high-traffic server blade"


def test_database_persistence():
    """Verify SQLite database table creation and parameterized recording."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    try:
        initialize_database(db_path=db_path)

        trade_id = record_trade_execution(
            symbol="AAPL",
            side="BUY",
            quantity=50.0,
            price=180.5,
            order_type="LIMIT",
            strategy="NEURO_FUZZY",
            regime=1,
            sentiment_score=0.65,
            allocation_score=0.20,
            execution_latency=2.1,
            slippage=0.04,
            status="FILLED",
            db_path=db_path
        )
        assert trade_id >= 1

        trades = fetch_recent_trades(limit=10, db_path=db_path)
        assert len(trades) == 1
        assert trades[0]["symbol"] == "AAPL"
        assert trades[0]["price"] == 180.5

        telem_id = record_telemetry(
            equity=100500.0,
            cash=80000.0,
            daily_pnl=500.0,
            active_positions=1,
            bfs_latency_ms=2.4,
            dfs_latency_ms=3.1,
            chassis_score=42.0,
            regime=1,
            sentiment_score=0.65,
            db_path=db_path
        )
        assert telem_id >= 1

        telems = fetch_recent_telemetry(limit=10, db_path=db_path)
        assert len(telems) == 1
        assert telems[0]["equity"] == 100500.0

        risk_id = record_risk_event(
            event_type="CIRCUIT_BREAKER_CHECK",
            details="All normal",
            action_taken="PASS",
            db_path=db_path
        )
        assert risk_id >= 1
    finally:
        if os.path.exists(db_path):
            os.remove(db_path)
