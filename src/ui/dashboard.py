"""Streamlit dashboard for OmniQuant's paper and demonstration engine."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import settings
from src.database import (
    fetch_recent_sentiment,
    fetch_recent_telemetry,
    fetch_recent_trades,
    fetch_recent_market_bars,
    get_system_state,
    initialize_database,
    record_risk_event,
    set_system_state,
)
from src.infrastructure.chassis_optimizer import optimize_chassis_layout
from src.infrastructure.graph_router import (
    DEFAULT_GATEWAY_NETWORK,
    find_path_bfs,
    find_path_dfs,
)

logger = logging.getLogger("omniquant.dashboard")


def _killswitch_state(db_path: str) -> bool:
    """Read Redis when available, then use persistent SQLite control state."""
    try:
        import redis
        client = redis.Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT,
                             db=settings.REDIS_DB, socket_timeout=0.2,
                             decode_responses=True)
        value = client.get("omniquant:killswitch")
        if value is not None:
            return str(value) == "1"
    except Exception as exc:
        logger.debug("Redis kill-switch read unavailable; checking SQLite: %s", exc)
    return get_system_state("omniquant:killswitch", "0", db_path=db_path) == "1"


def _set_killswitch(active: bool, db_path: str) -> None:
    """Persist the emergency stop for the engine and record the operator action."""
    value = "1" if active else "0"
    set_system_state("omniquant:killswitch", value, db_path=db_path)
    try:
        import redis
        client = redis.Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT,
                             db=settings.REDIS_DB, socket_timeout=0.2,
                             decode_responses=True)
        client.set("omniquant:killswitch", value)
    except Exception as exc:
        logger.info("Redis unavailable; kill switch stored in SQLite: %s", exc)
    record_risk_event(
        event_type="EMERGENCY_KILLSWITCH" if active else "EMERGENCY_KILLSWITCH_RESET",
        details="Operator action from the Streamlit dashboard.",
        action_taken="HALT_NEW_ORDERS" if active else "ALLOW_AFTER_RESET",
        db_path=db_path,
    )


def _price_figure(trades: List[Dict[str, Any]], symbol: str,
                  market_bars: List[Dict[str, Any]] | None = None) -> go.Figure:
    """Prefer persisted historical OHLC bars, with trades overlaid as markers."""
    relevant = [trade for trade in trades if trade["symbol"] == symbol]
    fig = go.Figure()
    if market_bars:
        bars = pd.DataFrame(market_bars)
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True, errors="coerce")
        bars = bars.dropna(subset=["timestamp"]).sort_values("timestamp")
        if not bars.empty:
            fig.add_trace(go.Candlestick(
                x=bars["timestamp"], open=bars["open"], high=bars["high"],
                low=bars["low"], close=bars["close"], name=f"{symbol} historical"
            ))
        if relevant:
            prices = pd.DataFrame(relevant)
            prices["timestamp"] = pd.to_datetime(prices["timestamp"], utc=True, errors="coerce")
            prices = prices.dropna(subset=["timestamp"])
            if not bars.empty:
                prices = prices[prices["timestamp"].between(
                    bars["timestamp"].min(), bars["timestamp"].max()
                )]
            for side, color, marker in (("BUY", "#35d07f", "triangle-up"),
                                        ("SELL", "#ff647c", "triangle-down")):
                selected = prices[prices["side"].str.upper() == side]
                if not selected.empty:
                    fig.add_trace(go.Scatter(
                        x=selected["timestamp"], y=selected["price"], mode="markers",
                        marker={"symbol": marker, "size": 12, "color": color}, name=side
                    ))
    elif relevant:
        prices = pd.DataFrame(relevant)
        prices["timestamp"] = pd.to_datetime(prices["timestamp"], utc=True, errors="coerce")
        prices = prices.dropna(subset=["timestamp"]).sort_values("timestamp")
        if not prices.empty:
            prices["bar"] = prices["timestamp"].dt.floor("min")
            candles = prices.groupby("bar").agg(
                open=("price", "first"), high=("price", "max"),
                low=("price", "min"), close=("price", "last")
            ).reset_index()
            fig.add_trace(go.Candlestick(
                x=candles["bar"], open=candles["open"], high=candles["high"],
                low=candles["low"], close=candles["close"], name=symbol
            ))
            for side, color, marker in (("BUY", "#35d07f", "triangle-up"),
                                        ("SELL", "#ff647c", "triangle-down")):
                selected = prices[prices["side"].str.upper() == side]
                if not selected.empty:
                    fig.add_trace(go.Scatter(
                        x=selected["timestamp"], y=selected["price"], mode="markers",
                        marker={"symbol": marker, "size": 12, "color": color}, name=side
                    ))
    else:
        rng = np.random.default_rng(42)
        dates = pd.date_range(end=datetime.now(timezone.utc), periods=30, freq="min")
        close = 180.0 + np.cumsum(rng.normal(0.0, 0.35, size=30))
        open_prices = np.r_[close[0], close[:-1]]
        wiggle = rng.uniform(0.05, 0.35, size=30)
        fig.add_trace(go.Candlestick(
            x=dates, open=open_prices, high=np.maximum(open_prices, close) + wiggle,
            low=np.minimum(open_prices, close) - wiggle, close=close,
            name=f"{symbol} demo data"
        ))
    fig.update_layout(template="plotly_dark", height=380, xaxis_rangeslider_visible=False,
                      margin={"l": 10, "r": 10, "t": 25, "b": 10},
                      yaxis_title="Price (USD)")
    return fig


def render_dashboard(db_path: str = settings.SQLITE_DATABASE, run_live: bool = True) -> None:
    """Render the operations, AI, infrastructure, and safety dashboard."""
    del run_live  # Kept for compatibility with earlier dashboard callers.
    st.set_page_config(page_title="OmniQuant | Trading Systems Lab", page_icon="⚡",
                       layout="wide", initial_sidebar_state="expanded")
    initialize_database(db_path)

    st.title("⚡ OmniQuant")
    st.caption("Paper trading and academic simulation control room")
    st.divider()

    active = _killswitch_state(db_path)
    left, right = st.columns([3, 1])
    with left:
        st.markdown("**Emergency trading control**")
        st.caption("The engine reads this state from Redis or the SQLite fallback before processing a tick.")
    with right:
        if active:
            st.error("TRADING HALTED")
            if st.button("Reset system", use_container_width=True):
                _set_killswitch(False, db_path)
                st.rerun()
        elif st.button("EMERGENCY HALT", type="primary", use_container_width=True):
            _set_killswitch(True, db_path)
            st.rerun()

    if active:
        st.error("Emergency stop is active. New orders are blocked until an operator resets it.")

    trades = fetch_recent_trades(limit=500, db_path=db_path)
    telemetry = fetch_recent_telemetry(limit=500, db_path=db_path)
    sentiments = fetch_recent_sentiment(limit=500, db_path=db_path)
    latest = telemetry[0] if telemetry else {}
    equity = float(latest.get("equity") or 100000.0)
    daily_pnl = float(latest.get("daily_pnl") or 0.0)
    regime = latest.get("regime_label") or "Not yet recorded"
    sentiment_score = latest.get("sentiment_score")

    kpis = st.columns(4)
    kpis[0].metric("Current Equity", f"${equity:,.2f}")
    kpis[1].metric("Daily P&L", f"${daily_pnl:+,.2f}")
    kpis[2].metric("Market Regime", regime)
    kpis[3].metric("Sentiment Score", "—" if sentiment_score is None else f"{sentiment_score:+.2f}")

    st.subheader("Market and portfolio")
    chart_left, chart_right = st.columns([3, 2])
    symbols = sorted({trade["symbol"] for trade in trades}) or ["AAPL"]
    selected_symbol = chart_left.selectbox("Market symbol", symbols)
    market_bars = fetch_recent_market_bars(selected_symbol, limit=500, db_path=db_path)
    chart_left.plotly_chart(_price_figure(trades, selected_symbol, market_bars), use_container_width=True)

    if telemetry:
        eq_df = pd.DataFrame(telemetry).sort_values("timestamp")
        eq_df["timestamp"] = pd.to_datetime(eq_df["timestamp"], utc=True, errors="coerce")
        eq_df = eq_df.dropna(subset=["timestamp"])
        eq_fig = go.Figure(go.Scatter(x=eq_df["timestamp"], y=eq_df["equity"],
                                     mode="lines+markers", name="Equity",
                                     line={"color": "#37d6ad", "width": 2}, fill="tozeroy"))
    else:
        eq_fig = go.Figure()
        eq_fig.add_annotation(text="Run the demo to populate the equity curve.",
                              x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    eq_fig.update_layout(template="plotly_dark", height=380, margin={"l": 10, "r": 10, "t": 25, "b": 10},
                         yaxis_title="Equity (USD)")
    chart_right.plotly_chart(eq_fig, use_container_width=True)

    if sentiments:
        s_df = pd.DataFrame(sentiments).sort_values("timestamp")
        sentiment_fig = go.Figure(go.Scatter(
            x=s_df["timestamp"], y=s_df["sentiment_score"], mode="lines+markers",
            name="Sentiment", line={"color": "#b78cff", "width": 2}
        ))
    else:
        sentiment_fig = go.Figure()
        sentiment_fig.add_annotation(text="No sentiment history recorded yet.",
                                     x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False)
    sentiment_fig.update_layout(template="plotly_dark", height=250,
                                yaxis={"range": [-1, 1], "title": "Polarity"},
                                margin={"l": 10, "r": 10, "t": 25, "b": 10})
    st.plotly_chart(sentiment_fig, use_container_width=True)

    st.divider()
    st.subheader("Infrastructure and routing")
    infra_a, infra_b = st.columns(2)
    bfs = find_path_bfs(DEFAULT_GATEWAY_NETWORK, "CLIENT_GW", "EXCHANGE_CORE")
    dfs = find_path_dfs(DEFAULT_GATEWAY_NETWORK, "CLIENT_GW", "CLEARING_HOUSE")
    bfs_latency = latest.get("bfs_latency_ms", bfs["latency_ms"])
    dfs_latency = latest.get("dfs_latency_ms", dfs["latency_ms"])
    infra_a.metric("BFS Latency", f"{bfs_latency:.3f} ms")
    infra_a.caption(f"BFS route: {' → '.join(bfs['path'])}")
    infra_a.metric("DFS Latency", f"{dfs_latency:.3f} ms")
    infra_a.caption(f"DFS route: {' → '.join(dfs['path'])}")

    chassis = optimize_chassis_layout(seed=42)
    weights = np.array([blade["traffic_weight"] for blade in chassis["grid"]]).reshape(3, 3)
    names = [[blade["name"] for blade in chassis["grid"][row * 3:(row + 1) * 3]]
             for row in range(3)]
    heat = go.Figure(go.Heatmap(z=weights, x=["0", "1", "2"], y=["0", "1", "2"],
                                text=names, texttemplate="%{text}<br>%{z:.1f}",
                                colorscale="Viridis", showscale=True))
    heat.update_layout(template="plotly_dark", height=300, title="3 × 3 server chassis (center: row 1, col 1)")
    infra_b.plotly_chart(heat, use_container_width=True)
    infra_b.caption(f"Optimization score {chassis['score']:.2f} · estimated latency "
                    f"{chassis['average_latency']:.3f} ms · improvement {chassis['improvement_percent']:.1f}%")

    st.divider()
    st.subheader("AI diagnostics")
    ai_cols = st.columns(6)
    for col, title, field, fmt in [
        (ai_cols[0], "RSI", "rsi", "{:.2f}"),
        (ai_cols[1], "MACD Histogram", "macd_hist", "{:+.4f}"),
        (ai_cols[2], "Rolling Volatility", "volatility", "{:.4%}"),
        (ai_cols[3], "Fuzzy Allocation", "allocation_score", "{:.2%}"),
        (ai_cols[4], "Liquidity Class", "liquidity_label", "{}"),
        (ai_cols[5], "Regime Cluster", "regime", "{}"),
    ]:
        value = latest.get(field)
        col.metric(title, "—" if value is None else fmt.format(value))

    st.subheader("Recent paper/simulation executions")
    if trades:
        columns = ["timestamp", "symbol", "side", "quantity", "price", "strategy", "regime",
                   "sentiment_score", "allocation_score", "execution_latency", "slippage", "status"]
        st.dataframe(pd.DataFrame(trades)[columns], use_container_width=True, hide_index=True)
    else:
        st.info("No executions recorded. Start with `python -m src.engine.main_loop --demo`.")


if __name__ == "__main__":
    render_dashboard(db_path=os.getenv("SQLITE_DATABASE", settings.SQLITE_DATABASE))
