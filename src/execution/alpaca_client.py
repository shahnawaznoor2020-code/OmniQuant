"""Experiment 1: Autonomous Trading Agent with Dynamic Risk and Portfolio Constraints.
Integrates with Alpaca Paper Trading API or transparent simulated fallback.
Features:
- Portfolio state tracking (equity, cash, positions, drawdown)
- Drawdown-based dynamic position sizing (reduces risk as drawdown grows)
- Circuit breaker triggers on severe drawdown
- Paper trading order execution and logging
"""

from typing import Dict, Any, List, Optional
import logging
import math
from src.config import settings
from src.ai_models.logic_engine import DeclarativeRuleEngine

logger = logging.getLogger("omniquant.trading_agent")

try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce
    HAS_ALPACA = True
except ImportError:
    HAS_ALPACA = False


class TradingAgent:
    """Autonomous quantitative trading agent with drawdown-adaptive risk limits."""

    def __init__(
        self,
        initial_equity: float = 100000.0,
        use_simulation: Optional[bool] = None
    ):
        self.use_simulation = (
            use_simulation if use_simulation is not None
            else (settings.SIMULATION_MODE or not (settings.ALPACA_API_KEY and settings.ALPACA_SECRET_KEY))
        )
        self.initial_equity = initial_equity
        self.peak_equity = initial_equity
        self.equity = initial_equity
        self.cash = initial_equity
        self.positions: Dict[str, Dict[str, float]] = {}  # symbol -> {shares, avg_price}
        self.last_prices: Dict[str, float] = {}
        self.circuit_breaker_active = False
        self.killswitch_active = False
        self.rule_engine = DeclarativeRuleEngine()

        self.alpaca_client = None
        if not self.use_simulation and HAS_ALPACA:
            try:
                self.alpaca_client = TradingClient(
                    api_key=settings.ALPACA_API_KEY,
                    secret_key=settings.ALPACA_SECRET_KEY,
                    paper=(settings.TRADING_MODE == "paper")
                )
                logger.info("Alpaca TradingClient initialized successfully.")
            except Exception as exc:
                logger.warning("Failed to connect to Alpaca (%s). Falling back to simulation mode.", exc)
                self.use_simulation = True

    def update_portfolio_state(self, current_market_prices: Dict[str, float]) -> Dict[str, float]:
        """Recalculates equity, cash, unrealized PnL, and current drawdown."""
        position_val = 0.0
        for sym, pos in self.positions.items():
            price = current_market_prices.get(sym, self.last_prices.get(sym, pos["avg_price"]))
            self.last_prices[sym] = price
            position_val += pos["shares"] * price

        self.equity = self.cash + position_val
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity

        drawdown = max(0.0, (self.peak_equity - self.equity) / max(self.peak_equity, 1e-4))

        # Circuit breaker trigger (> 15% drawdown halts active trading)
        if drawdown >= 0.15:
            self.circuit_breaker_active = True
        elif drawdown < 0.10:
            self.circuit_breaker_active = False

        return {
            "equity": round(self.equity, 2),
            "cash": round(self.cash, 2),
            "peak_equity": round(self.peak_equity, 2),
            "drawdown": round(drawdown, 4),
            "circuit_breaker": self.circuit_breaker_active
        }

    def calculate_position_size(
        self,
        symbol: str,
        price: float,
        allocation_weight: float
    ) -> Dict[str, Any]:
        """Calculates drawdown-adjusted share size.
        
        Sizing curve based on drawdown:
          - Drawdown < 5%  -> Normal allocation (100% of target weight)
          - 5% <= DD < 10% -> Moderate risk scaling (60% of target weight)
          - 10% <= DD < 15%-> Severe defense (20% of target weight)
          - DD >= 15%      -> 0% (Circuit breaker triggered)
        """
        if not math.isfinite(price) or price <= 0:
            raise ValueError("price must be finite and positive")
        if not math.isfinite(allocation_weight) or not 0 <= allocation_weight <= 1:
            raise ValueError("allocation_weight must be finite and between 0 and 1")
        drawdown = max(0.0, (self.peak_equity - self.equity) / max(self.peak_equity, 1e-4))

        if self.circuit_breaker_active or drawdown >= 0.15:
            scaling_factor = 0.0
            risk_tier = "CIRCUIT_BREAKER_HALT"
        elif drawdown >= 0.10:
            scaling_factor = 0.20
            risk_tier = "SEVERE_DEFENSE"
        elif drawdown >= 0.05:
            scaling_factor = 0.60
            risk_tier = "MODERATE_REDUCTION"
        else:
            scaling_factor = 1.00
            risk_tier = "NORMAL_EQUITY"

        effective_weight = allocation_weight * scaling_factor
        target_dollar_allocation = self.equity * effective_weight
        target_shares = int(target_dollar_allocation // max(price, 0.01))

        return {
            "symbol": symbol,
            "target_shares": target_shares,
            "effective_weight": round(effective_weight, 4),
            "scaling_factor": scaling_factor,
            "risk_tier": risk_tier,
            "drawdown": round(drawdown, 4)
        }

    def validate_risk(self, order_dict: Dict[str, Any]) -> bool:
        """Validate all order safety rules before either broker or simulation execution."""
        proposal = dict(order_dict)
        symbol = proposal.get("symbol")
        price = proposal.get("price", 0.0)
        try:
            curr = self.positions.get(symbol, {"shares": 0.0})
            proposal["portfolio_equity"] = self.equity
            proposal["portfolio_cash"] = self.cash
            proposal["circuit_breaker_active"] = self.circuit_breaker_active
            proposal["killswitch_active"] = self.killswitch_active or bool(proposal.get("killswitch_active", False))
            proposal["current_position_value"] = curr["shares"] * float(price)
        except (TypeError, ValueError, KeyError):
            proposal["current_position_value"] = 0.0
        result = self.rule_engine.validate_trade(proposal)
        return bool(result["approved"])

    def generate_order(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        order_type: str = "LIMIT"
    ) -> Dict[str, Any]:
        """Generates order payload enriched with portfolio metadata for the logic rule engine."""
        curr_pos = self.positions.get(symbol, {"shares": 0, "avg_price": 0.0})
        curr_val = curr_pos["shares"] * price

        return {
            "symbol": symbol,
            "side": side.upper(),
            "quantity": quantity,
            "price": price,
            "order_type": order_type.upper(),
            "portfolio_equity": self.equity,
            "portfolio_cash": self.cash,
            "current_position_value": curr_val,
            "circuit_breaker_active": self.circuit_breaker_active,
            "killswitch_active": False  # Evaluated dynamically by engine
        }

    def execute_order(self, order: Dict[str, Any]) -> Dict[str, Any]:
        """Executes the order via Alpaca paper API or local simulated ledger."""
        if not self.validate_risk(order):
            logger.warning("Order rejected before execution: %s", order)
            return {"status": "REJECTED_RISK", "broker_order_id": None,
                    "symbol": order.get("symbol"), "side": order.get("side"),
                    "quantity": order.get("quantity"), "price": order.get("price")}
        symbol = order["symbol"]
        side = str(order["side"]).upper()
        qty = float(order["quantity"])
        price = float(order["price"])
        order_cost = qty * price

        if not self.use_simulation and self.alpaca_client:
            try:
                alpaca_side = OrderSide.BUY if side == "BUY" else OrderSide.SELL
                if order.get("order_type", "LIMIT").upper() == "MARKET":
                    req = MarketOrderRequest(symbol=symbol, qty=qty, side=alpaca_side,
                                             time_in_force=TimeInForce.DAY)
                else:
                    req = LimitOrderRequest(symbol=symbol, qty=qty, side=alpaca_side,
                                            limit_price=price, time_in_force=TimeInForce.GTC)
                submitted = self.alpaca_client.submit_order(order_data=req)
                return {
                    "status": "SUBMITTED_PAPER",
                    "broker_order_id": str(submitted.id),
                    "symbol": symbol,
                    "side": side,
                    "quantity": qty,
                    "price": price
                }
            except Exception as exc:
                logger.warning("Alpaca order submission failed (%s). Executing via simulation ledger.", exc)

        # Simulation ledger execution
        if side == "BUY":
            self.cash -= order_cost
            curr = self.positions.get(symbol, {"shares": 0.0, "avg_price": price})
            total_shares = curr["shares"] + qty
            avg_price = ((curr["shares"] * curr["avg_price"]) + order_cost) / max(total_shares, 1.0)
            self.positions[symbol] = {"shares": total_shares, "avg_price": avg_price}
        elif side == "SELL":
            self.cash += order_cost
            if symbol in self.positions:
                self.positions[symbol]["shares"] = max(0.0, self.positions[symbol]["shares"] - qty)
                if self.positions[symbol]["shares"] == 0:
                    del self.positions[symbol]

        self.last_prices[symbol] = price
        self.equity = self.cash + sum(
            position["shares"] * self.last_prices.get(sym, position["avg_price"])
            for sym, position in self.positions.items()
        )

        return {
            "status": "FILLED_SIMULATED",
            "broker_order_id": f"SIM-{symbol}-{int(qty)}",
            "symbol": symbol,
            "side": side,
            "quantity": qty,
            "price": price
        }
