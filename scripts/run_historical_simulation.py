"""Replay the bundled actual daily OHLCV sample through OmniQuant in simulation mode."""

import argparse
import asyncio
import csv
from collections import defaultdict
from pathlib import Path

from src.config import settings
from src.database import fetch_recent_trades, record_market_bar, record_trade_execution
from src.engine.main_loop import OmniQuantMasterEngine


DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "historical_ohlcv_2026-09-09_to_2026-10-06.csv"
WARMUP_BARS = 10
ASSUMED_SPREAD_USD = 0.01


def load_bars(path: Path = DATA_FILE):
    by_date = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            row.update({key: float(row[key]) for key in ("open", "high", "low", "close", "volume")})
            by_date[row["date"]].append(row)
    return dict(sorted(by_date.items()))


async def replay(db_path: str = settings.SQLITE_DATABASE, data_path: Path = DATA_FILE):
    bars_by_date = load_bars(data_path)
    dates = list(bars_by_date)
    symbols = sorted({bar["symbol"] for bars in bars_by_date.values() for bar in bars})
    if len(dates) <= WARMUP_BARS or not symbols:
        raise ValueError("Historical replay needs more than ten sessions and at least one symbol")

    # The first ten actual sessions warm the indicators; the remaining sessions are replayed.
    engine = OmniQuantMasterEngine(db_path=db_path, use_simulation=True)
    engine.symbols = symbols
    engine.price_history = {
        symbol: [next(bar["close"] for bar in bars_by_date[date] if bar["symbol"] == symbol)
                 for date in dates[:WARMUP_BARS]]
        for symbol in symbols
    }

    outcomes = []
    closing_prices = {}
    for date, bars in bars_by_date.items():
        timestamp = f"{date}T20:00:00+00:00"  # 4:00 PM US Eastern during daylight time.
        for bar in bars:
            if date == dates[-1]:
                closing_prices[bar["symbol"]] = bar["close"]
            record_market_bar(
                bar["symbol"], timestamp, bar["open"], bar["high"], bar["low"],
                bar["close"], bar["volume"], db_path=db_path
            )
            if date not in dates[WARMUP_BARS:]:
                continue
            result = await engine.process_market_tick(
                symbol=bar["symbol"], price=bar["close"], volume=bar["volume"],
                spread=ASSUMED_SPREAD_USD, timestamp=timestamp
            )
            outcomes.append({
                "date": date, "symbol": bar["symbol"], "close": bar["close"],
                "approved": result["approved"], "execution": result["execution"],
                "equity": result["portfolio"]["equity"], "cash": result["portfolio"]["cash"],
            })

    # Close any replay positions at the final historical close. These are
    # explicit simulated SELL fills, visible beside the BUY fills in the UI.
    agent = engine.agent
    agent.update_portfolio_state(closing_prices)
    exit_timestamp = f"{dates[-1]}T20:00:00+00:00"
    for symbol, position in list(agent.positions.items()):
        quantity = position["shares"]
        price = closing_prices[symbol]
        order = agent.generate_order(symbol, "SELL", quantity, price)
        order["killswitch_active"] = False
        fill = agent.execute_order(order)
        if fill["status"] == "REJECTED_RISK":
            raise RuntimeError(f"Historical replay could not close {symbol}: {fill}")
        record_trade_execution(
            symbol=symbol, side="SELL", quantity=quantity, price=price,
            order_type="MARKET", strategy="HISTORICAL_REPLAY_EXIT",
            execution_latency=0.0, slippage=ASSUMED_SPREAD_USD,
            status="FILLED_SIMULATED", broker_order_id=fill["broker_order_id"],
            timestamp=exit_timestamp, db_path=db_path
        )
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=settings.SQLITE_DATABASE, help="SQLite file shown by the dashboard")
    parser.add_argument("--data", type=Path, default=DATA_FILE, help="Daily OHLCV CSV file")
    args = parser.parse_args()
    outcomes = asyncio.run(replay(args.db, args.data))
    executions = [row for row in outcomes if row["execution"]]
    exit_trades = [row for row in fetch_recent_trades(limit=1000, db_path=args.db)
                   if row["strategy"] == "HISTORICAL_REPLAY_EXIT"]
    print(f"Replayed {len(outcomes)} historical ticks across {len({r['date'] for r in outcomes})} sessions.")
    print(f"Approved ticks: {sum(row['approved'] for row in outcomes)}; simulated executions: {len(executions)}.")
    print(f"Recorded simulated sell executions: {len(exit_trades)}.")
    print(f"Ending simulated equity: ${outcomes[-1]['equity']:,.2f}; cash: ${outcomes[-1]['cash']:,.2f}.")
    print("No broker connection or live orders were used. Assumed spread: $0.01 per share.")


if __name__ == "__main__":
    main()
