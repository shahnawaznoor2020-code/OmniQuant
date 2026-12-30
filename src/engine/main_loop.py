"""Master Asynchronous Execution Pipeline for OmniQuant.
Orchestrates the 10 experiments across 1-minute simulated market bars:
Market Data -> Technicals -> Regime & Perceptron -> Neuro-Fuzzy FIS ->
FinBERT Sentiment -> Logic Rule Engine -> Position Sizing ->
Dark Pool Minimax -> Infrastructure Router -> Paper/Sim Execution -> SQLite Telemetry.
"""

import asyncio
import time
import argparse
import logging
from typing import Dict, List, Any, Optional
import numpy as np

from src.config import settings
from src.database import (
    initialize_database,
    record_trade_execution,
    record_telemetry,
    record_risk_event,
    set_system_state,
    get_system_state,
    record_sentiment_history
)
from src.infrastructure.graph_router import find_path_bfs, find_path_dfs, DEFAULT_GATEWAY_NETWORK
from src.infrastructure.chassis_optimizer import optimize_chassis_layout
from src.ai_models.logic_engine import DeclarativeRuleEngine
from src.ai_models.dual_neural_net import LiquidityPerceptron, MarketRegimeClustering
from src.ai_models.neuro_fuzzy import (
    calculate_rsi,
    calculate_macd,
    calculate_rolling_volatility,
    MultiAssetFIS,
    HybridNeuroFuzzy
)
from src.ai_models.finbert_nlp import FinBERTSentimentAnalyzer
from src.execution.alpaca_client import TradingAgent
from src.execution.dark_pool import DarkPoolMinimaxEngine

# Setup structured logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("omniquant.main_loop")


class OmniQuantMasterEngine:
    """Master Async Pipeline orchestrating all 10 experiments in a single workflow."""

    def __init__(self, db_path: Optional[str] = None, use_simulation: bool = True):
        self.db_path = db_path or settings.SQLITE_DATABASE
        initialize_database(self.db_path)

        # 1. Trading Agent
        self.agent = TradingAgent(initial_equity=100000.0, use_simulation=use_simulation)
        self.redis_client = None
        try:
            import redis
            candidate = redis.Redis(host=settings.REDIS_HOST, port=settings.REDIS_PORT,
                                    db=settings.REDIS_DB, socket_timeout=0.2,
                                    decode_responses=True)
            candidate.ping()
            self.redis_client = candidate
        except Exception as exc:
            logger.info("Redis unavailable; using process-local kill switch: %s", exc)
        # 2. Logic Engine
        self.logic_engine = DeclarativeRuleEngine(
            max_position_pct=settings.MAX_POSITION_PERCENT,
            min_cash_pct=settings.MIN_CASH_PERCENT
        )
        # 3. Infrastructure & Router
        self.network = DEFAULT_GATEWAY_NETWORK
        self.bfs_route = find_path_bfs(self.network, "CLIENT_GW", "EXCHANGE_CORE")
        self.dfs_route = find_path_dfs(self.network, "CLIENT_GW", "CLEARING_HOUSE")
        self.chassis_res = optimize_chassis_layout(seed=42, max_iterations=500)
        # 5. Dark Pool Minimax
        self.dark_pool = DarkPoolMinimaxEngine(max_slices=4)
        # 6, 7, 8. Fuzzy & Neuro-Fuzzy
        self.multi_fis = MultiAssetFIS()
        self.neuro_fuzzy = HybridNeuroFuzzy()
        # 9. Dual Neural Net
        self.perceptron = LiquidityPerceptron()
        self.regime_cluster = MarketRegimeClustering(n_clusters=3)
        self._pretrain_dual_models()
        # 10. FinBERT Sentiment
        self.sentiment_analyzer = FinBERTSentimentAnalyzer(use_offline_simulation=True)

        self.killswitch_active = False
        self.symbols = ["AAPL", "MSFT", "NVDA"]
        # History buffer for price series per symbol
        self.price_history: Dict[str, List[float]] = {
            "AAPL": [180.0 + float(i * 0.2) for i in range(30)],
            "MSFT": [420.0 - float(i * 0.1) for i in range(30)],
            "NVDA": [120.0 + float(i * 0.4) for i in range(30)]
        }

    def _pretrain_dual_models(self) -> None:
        """Initializes Perceptron & Clustering with baseline training matrices."""
        # Perceptron synthetic training
        X_liq = np.array([
            [0.02, 0.90], [0.03, 0.85], [0.01, 0.95],
            [0.35, 0.10], [0.40, 0.05], [0.30, 0.15]
        ])
        y_liq = np.array([1, 1, 1, 0, 0, 0])
        self.perceptron.fit(X_liq, y_liq)

        # Clustering regime baseline
        rng = np.random.default_rng(42)
        cluster_data = np.vstack([
            rng.normal(loc=[0.001, 0.008], scale=0.001, size=(25, 2)),
            rng.normal(loc=[0.002, 0.020], scale=0.002, size=(25, 2)),
            rng.normal(loc=[-0.004, 0.055], scale=0.004, size=(25, 2))
        ])
        self.regime_cluster.fit(cluster_data)

        # Deterministic demo training targets provide an observable ANN learning step.
        returns = rng.normal(0.0, 0.015, size=128)
        spreads = rng.uniform(0.001, 0.05, size=128)
        volumes = rng.uniform(100.0, 20000.0, size=128)
        volatilities = rng.uniform(0.003, 0.08, size=128)
        momentum = rng.normal(0.0, 0.04, size=128)
        training_features = np.column_stack((returns, spreads, volumes, volatilities, momentum))
        training_targets = np.column_stack((
            4.0 * np.tanh(returns * 45.0 + momentum * 12.0),
            np.clip(1.0 + volatilities * 8.0, 0.5, 2.0),
        ))
        self.neuro_fuzzy_training_loss = self.neuro_fuzzy.train(
            training_features, training_targets, epochs=20
        )
        logger.info("Neuro-fuzzy training loss %.5f -> %.5f",
                    self.neuro_fuzzy_training_loss[0], self.neuro_fuzzy_training_loss[-1])

    def trigger_killswitch(self, active: bool = True) -> None:
        """Emergency Stop activation or deactivation."""
        self.killswitch_active = active
        self.agent.killswitch_active = active
        set_system_state("omniquant:killswitch", "1" if active else "0", db_path=self.db_path)
        if self.redis_client is not None:
            try:
                self.redis_client.set("omniquant:killswitch", "1" if active else "0")
            except Exception as exc:
                logger.error("Could not update Redis kill switch: %s", exc)
        if active:
            logger.critical("EMERGENCY KILLSWITCH TRIGGERED! Halting all order execution.")
            if self.agent.alpaca_client is not None:
                try:
                    self.agent.alpaca_client.cancel_orders()
                    self.agent.alpaca_client.close_all_positions(cancel_orders=True)
                except Exception as exc:
                    logger.error("Paper broker cancel/liquidation attempt failed: %s", exc)
            elif self.agent.use_simulation:
                for symbol, position in self.agent.positions.items():
                    mark = self.agent.last_prices.get(symbol, position["avg_price"])
                    self.agent.cash += position["shares"] * mark
                self.agent.positions.clear()
                self.agent.equity = self.agent.cash
            record_risk_event(
                event_type="EMERGENCY_KILLSWITCH",
                details="Emergency halt activated via command or dashboard.",
                action_taken="HALT_NEW_ORDERS",
                db_path=self.db_path
            )
        else:
            logger.info("Emergency killswitch RESET to nominal.")

    def _refresh_killswitch(self) -> None:
        """Read shared Redis stop state; fail closed when an existing connection errors."""
        previous_state = self.killswitch_active
        if self.redis_client is None:
            active = get_system_state(
                "omniquant:killswitch", "0", db_path=self.db_path
            ) == "1"
        else:
            try:
                value = self.redis_client.get("omniquant:killswitch")
                active = (str(value) == "1" if value is not None else
                          get_system_state("omniquant:killswitch", "0", db_path=self.db_path) == "1")
            except Exception as exc:
                logger.error("Kill switch state could not be verified; halting new orders: %s", exc)
                active = True
        if active and not previous_state:
            self.trigger_killswitch(True)
        else:
            self.killswitch_active = active
            self.agent.killswitch_active = active

    async def process_market_tick(
        self,
        symbol: str,
        price: float,
        volume: float,
        spread: float,
        headline: Optional[str] = None,
        timestamp: Optional[str] = None
    ) -> Dict[str, Any]:
        """Runs the complete 10-step pipeline for an incoming market tick."""
        await asyncio.to_thread(self._refresh_killswitch)
        if (not np.isfinite([price, volume, spread]).all() or
                price <= 0 or volume < 0 or spread < 0):
            raise ValueError("Market tick must have positive price and finite non-negative volume/spread")
        t_start = time.perf_counter()

        # Step 1: Append price history
        if symbol not in self.price_history:
            self.price_history[symbol] = [price] * 30
        self.price_history[symbol].append(price)
        prices = np.array(self.price_history[symbol][-50:])

        # Step 2: Technical Indicators
        rsi = calculate_rsi(prices)
        macd_line, sig_line, macd_hist = calculate_macd(prices)
        vol = calculate_rolling_volatility(prices)

        # Step 3: Dual Learning System (Exp 9)
        # Normalize spread and volume
        liq_res = self.perceptron.classify_liquidity(spread=spread / 0.5, volume=volume / 10000.0)
        regime_res = self.regime_cluster.predict_regime(np.array([price * 0.001, vol]))
        regime_id = regime_res["regime"]

        # Step 4: Neuro-Fuzzy & Continuous Fuzzy (Exp 6, 7, 8)
        previous_price = prices[-2] if len(prices) > 1 else price
        momentum_reference = prices[-15] if len(prices) >= 15 else prices[0]
        returns = float(price / previous_price - 1.0) if previous_price > 0 else 0.0
        momentum = float(price / momentum_reference - 1.0) if momentum_reference > 0 else 0.0
        neuro_features = np.array([returns, spread, volume, vol, momentum])
        neuro_fuzzy_score = self.neuro_fuzzy.compute_neuro_fuzzy_allocation(
            rsi=rsi,
            macd_hist=macd_hist,
            volatility=vol,
            features=neuro_features
        )

        # Experiment 7: evaluate the whole tracked universe and use this asset's
        # normalized portfolio weight alongside its learned neuro-fuzzy score.
        asset_metrics = {}
        for asset in self.symbols:
            asset_prices = np.asarray(self.price_history.get(asset, [price]), dtype=np.float64)
            _, _, asset_macd_hist = calculate_macd(asset_prices)
            asset_metrics[asset] = {
                "rsi": calculate_rsi(asset_prices),
                "macd_hist": asset_macd_hist,
                "volatility": calculate_rolling_volatility(asset_prices),
            }
        multi_asset_allocations = self.multi_fis.allocate_portfolio(
            asset_metrics, max_total_exposure=1.0 - settings.MIN_CASH_PERCENT
        )
        alloc_score = 0.5 * neuro_fuzzy_score + 0.5 * multi_asset_allocations.get(symbol, 0.0)

        # Step 5: FinBERT Sentiment (Exp 10)
        if headline:
            sent_res = await asyncio.to_thread(self.sentiment_analyzer.analyze_headline, headline)
            await asyncio.to_thread(
                self.sentiment_analyzer.cache_sentiment_in_redis, sent_res["score"], ttl=300
            )

        cached_sent = await asyncio.to_thread(self.sentiment_analyzer.get_cached_sentiment)
        sentiment_score = cached_sent["score"]
        if cached_sent["is_stale"]:
            logger.warning("SENTIMENT_STALE detected on %s tick. Relying strictly on technicals.", symbol)
        await asyncio.to_thread(record_sentiment_history,
            headline=headline or "No new headline; cached sentiment status",
            sentiment_score=sentiment_score,
            label=sent_res["label"] if headline else cached_sent["status"],
            timestamp=timestamp,
            is_stale=cached_sent["is_stale"], db_path=self.db_path
        )

        # Sentiment modulation: blend sentiment into final allocation weight
        modulated_alloc = np.clip(alloc_score * (1.0 + 0.3 * sentiment_score), 0.0, settings.MAX_POSITION_PERCENT)

        # Step 6: Position Sizing & Drawdown Adjustment (Exp 1)
        sizing = self.agent.calculate_position_size(symbol, price, modulated_alloc)
        target_shares = sizing["target_shares"]

        # Step 7: Order Generation & Declarative Rule Engine (Exp 2)
        order_proposal = self.agent.generate_order(
            symbol=symbol,
            side="BUY" if target_shares > 0 else "HOLD",
            quantity=target_shares,
            price=price
        )
        order_proposal["killswitch_active"] = self.killswitch_active

        rule_check = self.logic_engine.validate_trade(order_proposal)

        execution_record: Optional[Dict[str, Any]] = None

        if rule_check["approved"] and target_shares > 0:
            # Step 8: Dark Pool Minimax Execution (Exp 5)
            block_plan = self.dark_pool.schedule_block_execution(
                total_shares=target_shares, bid_ask_spread=spread
            )

            # Step 9: Infrastructure Router (Exp 3 & 4)
            bfs_res = self.bfs_route
            dfs_res = self.dfs_route
            if not bfs_res["found"] or not dfs_res["found"]:
                rule_check["approved"] = False
                rule_check["violations"].append("Required infrastructure route unavailable")
                await asyncio.to_thread(
                    record_risk_event, "ROUTE_UNAVAILABLE", str(rule_check["violations"]),
                    "ORDER_BLOCKED", symbol=symbol, timestamp=timestamp, db_path=self.db_path
                )
            else:
                slice_results = []
                for slice_quantity in block_plan["slice_schedule"]:
                    if slice_quantity <= 0:
                        continue
                    child_order = self.agent.generate_order(symbol, "BUY", slice_quantity, price)
                    child_order["killswitch_active"] = self.killswitch_active
                    slice_result = await asyncio.to_thread(self.agent.execute_order, child_order)
                    slice_results.append(slice_result)
                    if slice_result["status"] == "REJECTED_RISK":
                        logger.warning("Minimax slice rejected; remaining child orders cancelled")
                        break

                successful = [item for item in slice_results if item["status"] != "REJECTED_RISK"]
                if successful:
                    executed_shares = sum(float(item["quantity"]) for item in successful)
                    exec_res = successful[-1]
                    status = ("PARTIALLY_FILLED_SIMULATED" if len(successful) < len(slice_results)
                              else exec_res["status"])
                    latency_ms = (time.perf_counter() - t_start) * 1000.0
                    await asyncio.to_thread(record_trade_execution,
                        symbol=symbol, side="BUY", quantity=executed_shares, price=price,
                        order_type="LIMIT", strategy="NEURO_FUZZY_MINIMAX", regime=regime_id,
                        sentiment_score=sentiment_score, allocation_score=float(modulated_alloc),
                        execution_latency=latency_ms, slippage=block_plan["expected_penalty"],
                        status=status, broker_order_id=exec_res.get("broker_order_id"),
                        timestamp=timestamp,
                        db_path=self.db_path
                    )
                    execution_record = {
                        "shares": executed_shares, "slices": block_plan["slice_schedule"],
                        "bfs_route": bfs_res["path"], "bfs_latency": bfs_res["latency_ms"],
                        "dfs_latency": dfs_res["latency_ms"], "status": status
                    }
        else:
            if not rule_check["approved"]:
                await asyncio.to_thread(record_risk_event,
                    event_type="RULE_ENGINE_REJECTION",
                    symbol=symbol,
                    details=f"Violations: {rule_check['violations']}",
                    action_taken="ORDER_BLOCKED",
                    timestamp=timestamp,
                    db_path=self.db_path
                )

        # Update Portfolio & Telemetry
        state = self.agent.update_portfolio_state({symbol: price})
        await asyncio.to_thread(record_telemetry,
            timestamp=timestamp,
            equity=state["equity"],
            cash=state["cash"],
            daily_pnl=state["equity"] - self.agent.initial_equity,
            active_positions=len(self.agent.positions),
            bfs_latency_ms=self.bfs_route["latency_ms"],
            dfs_latency_ms=self.dfs_route["latency_ms"],
            chassis_score=self.chassis_res["score"],
            regime=regime_id,
            sentiment_score=sentiment_score,
            rsi=rsi,
            macd_hist=macd_hist,
            volatility=vol,
            allocation_score=float(modulated_alloc),
            liquidity_label=liq_res["label"],
            regime_label=regime_res["label"],
            kill_switch_active=self.killswitch_active,
            db_path=self.db_path
        )

        return {
            "symbol": symbol,
            "price": price,
            "rsi": round(rsi, 2),
            "macd_hist": round(macd_hist, 4),
            "regime": regime_res["label"],
            "liquidity": liq_res["label"],
            "fuzzy_allocation": round(float(modulated_alloc), 4),
            "multi_asset_allocation": multi_asset_allocations.get(symbol, 0.0),
            "sentiment_score": round(sentiment_score, 4),
            "approved": rule_check["approved"],
            "execution": execution_record,
            "portfolio": state
        }

    async def run_demo_simulation(self, steps: int = 10) -> None:
        """Academic Demonstration Mode: Emits deterministic simulated market ticks."""
        print("\n" + "="*80)
        print(" OMNIQUANT: INTELLIGENT HIGH-SPEED AUTONOMOUS TRADING DEMONSTRATION")
        print("="*80)
        print("Infrastructure chassis score: "
              f"{self.chassis_res['score']:.2f} (estimated {self.chassis_res['average_latency']:.3f} ms)")
        print("Neuro-fuzzy training MSE: "
              f"{self.neuro_fuzzy_training_loss[0]:.5f} -> {self.neuro_fuzzy_training_loss[-1]:.5f}")

        demo_scenarios = [
            ("AAPL", 182.50, 8500.0, 0.015, "Apple reports massive quarterly profit beating analyst predictions"),
            ("MSFT", 418.00, 4200.0, 0.020, "Microsoft unveils new generative enterprise cloud capability"),
            ("NVDA", 124.00, 12000.0, 0.010, "Nvidia GPU demand remains resilient across global data centers"),
            ("AAPL", 183.10, 7800.0, 0.012, "Institutional inflows lift mega-cap technology shares"),
            ("MSFT", 416.50, 3100.0, 0.025, None),  # Test sentiment TTL / caching
            ("NVDA", 126.80, 15000.0, 0.008, "Analysts upgrade semiconductor sector with higher price targets"),
        ]

        for step_idx in range(min(steps, len(demo_scenarios))):
            sym, px, vol, spd, hdl = demo_scenarios[step_idx]
            print(f"\n[BAR {step_idx + 1}/{steps}] Processing Tick for {sym} | Price: ${px:.2f} | Vol: {vol}")
            if hdl:
                print(f"  Headlines: \"{hdl}\"")

            tick_out = await self.process_market_tick(
                symbol=sym,
                price=px,
                volume=vol,
                spread=spd,
                headline=hdl
            )

            print(f"  AI Inference: Regime={tick_out['regime']} | Liquidity={tick_out['liquidity']}")
            print(f"  Soft-Computing: RSI={tick_out['rsi']} | MACD Hist={tick_out['macd_hist']} | "
                  f"Fuzzy Alloc={tick_out['fuzzy_allocation'] * 100:.1f}% | "
                  f"Multi-asset weight={tick_out['multi_asset_allocation'] * 100:.1f}%")
            print(f"  Sentiment: Score={tick_out['sentiment_score']} | Approved by Rule Engine={tick_out['approved']}")

            if tick_out["execution"]:
                exec_info = tick_out["execution"]
                print(f"  Execution: {exec_info['shares']} shares sliced via Minimax into {exec_info['slices']}")
                print(f"  Infrastructure: BFS {exec_info['bfs_route']} ({exec_info['bfs_latency']}ms); "
                      f"DFS latency {exec_info['dfs_latency']}ms")

            print(f"  Portfolio State: Equity=${tick_out['portfolio']['equity']:,.2f} | Cash=${tick_out['portfolio']['cash']:,.2f}")
            await asyncio.sleep(0.05)

        print("\n" + "="*80)
        print(" OMNIQUANT DEMONSTRATION COMPLETE: ALL 10 EXPERIMENTS SUCCESSFULLY EXECUTED.")
        print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="OmniQuant Master Engine")
    parser.add_argument("--demo", action="store_true", help="Run academic demonstration mode")
    parser.add_argument("--steps", type=int, default=6, help="Number of simulation steps")
    args = parser.parse_args()

    engine = OmniQuantMasterEngine()
    try:
        import uvloop
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
    except ImportError:
        logger.debug("uvloop unavailable; using the platform asyncio event loop")
    if args.demo:
        asyncio.run(engine.run_demo_simulation(steps=args.steps))
    else:
        asyncio.run(engine.run_demo_simulation(steps=args.steps))


if __name__ == "__main__":
    main()
