"""Experiment 2: Declarative/Logic Rule Engine for Trading-Policy Verification.
Enforces strict quantitative rules before any order can reach the execution layer:
1. Maximum position value <= 25% of total portfolio equity.
2. Cash reserve >= 10% of total portfolio equity.
3. No trading when circuit breaker is active.
4. No trading when emergency kill switch is active.
"""

from typing import Dict, Any, List
import logging
import math
from src.config import settings

logger = logging.getLogger("omniquant.logic_engine")


class DeclarativeRuleEngine:
    """Evaluates declarative trading policies against incoming trade orders."""

    def __init__(
        self,
        max_position_pct: float = settings.MAX_POSITION_PERCENT,
        min_cash_pct: float = settings.MIN_CASH_PERCENT
    ):
        self.max_position_pct = max_position_pct
        self.min_cash_pct = min_cash_pct

    def validate_trade(self, trade_order: Dict[str, Any]) -> Dict[str, Any]:
        """Validates a trade order against declarative risk and policy constraints.

        Expected fields in trade_order:
            - symbol: str
            - side: "BUY" or "SELL"
            - quantity: float (> 0)
            - price: float (> 0)
            - portfolio_equity: float (> 0)
            - portfolio_cash: float
            - current_position_value: float (existing value held in this symbol)
            - circuit_breaker_active: bool
            - killswitch_active: bool

        Returns:
            {
                "approved": bool,
                "violations": List[str],
                "rules_checked": List[str]
            }
        """
        rules_checked: List[str] = [
            "RULE_EMERGENCY_KILLSWITCH",
            "RULE_CIRCUIT_BREAKER",
            "RULE_MAX_POSITION_LIMIT",
            "RULE_MIN_CASH_RESERVE",
            "RULE_ORDER_SANITY"
        ]
        violations: List[str] = []

        # 1. Kill Switch
        if trade_order.get("killswitch_active", False):
            violations.append("Emergency Kill Switch is ACTIVE: All trading halted.")

        # 2. Circuit Breaker
        if trade_order.get("circuit_breaker_active", False):
            violations.append("Circuit Breaker is ACTIVE: Trading paused due to extreme drawdown or market turbulence.")

        # Extract numerical parameters
        try:
            quantity = float(trade_order.get("quantity", 0.0))
            price = float(trade_order.get("price", 0.0))
            equity = float(trade_order.get("portfolio_equity", 0.0))
            cash = float(trade_order.get("portfolio_cash", 0.0))
            curr_pos_val = float(trade_order.get("current_position_value", 0.0))
        except (TypeError, ValueError, OverflowError):
            violations.append("Invalid numeric order or portfolio field.")
            return {"approved": False, "violations": violations, "rules_checked": rules_checked}
        side = str(trade_order.get("side", "BUY")).upper()

        # 3. Order Sanity
        if not math.isfinite(quantity) or quantity <= 0:
            violations.append(f"Invalid quantity: {quantity}. Must be greater than 0.")
        if not math.isfinite(price) or price <= 0:
            violations.append(f"Invalid price: {price}. Must be greater than 0.")
        if not math.isfinite(equity) or equity <= 0:
            violations.append(f"Invalid portfolio equity: {equity}. Must be positive.")
        if not math.isfinite(cash) or cash < 0:
            violations.append("Invalid portfolio cash: must be finite and non-negative.")
        if not math.isfinite(curr_pos_val) or curr_pos_val < 0:
            violations.append("Invalid current position value: must be finite and non-negative.")
        if side not in {"BUY", "SELL"}:
            violations.append("Invalid side: expected BUY or SELL.")

        order_value = quantity * price

        # If sanity checks failed, return early
        if violations:
            return {
                "approved": False,
                "violations": violations,
                "rules_checked": rules_checked
            }

        if side == "BUY":
            # 4. Max Position Limit (current position + new order <= max_position_pct * equity)
            proposed_position_val = curr_pos_val + order_value
            max_allowed_val = self.max_position_pct * equity
            if proposed_position_val > (max_allowed_val + 1e-5):
                violations.append(
                    f"Max Position Violation: Proposed position value ${proposed_position_val:.2f} "
                    f"exceeds limit ${max_allowed_val:.2f} ({self.max_position_pct * 100:.1f}% of equity)."
                )
            # 5. Min Cash Reserve (remaining cash after purchase >= min_cash_pct * equity)
            remaining_cash = cash - order_value
            min_required_cash = self.min_cash_pct * equity
            if remaining_cash < (min_required_cash - 1e-5):
                violations.append(
                    f"Min Cash Violation: Remaining cash ${remaining_cash:.2f} would drop below required "
                    f"reserve ${min_required_cash:.2f} ({self.min_cash_pct * 100:.1f}% of equity)."
                )
        elif order_value > curr_pos_val + 1e-5:
            violations.append("Sell quantity exceeds the current position value.")

        approved = len(violations) == 0
        if not approved:
            logger.warning("Trade rejected for %s: %s", trade_order.get("symbol"), violations)

        return {
            "approved": approved,
            "violations": violations,
            "rules_checked": rules_checked
        }


# Global singleton instance
rule_engine = DeclarativeRuleEngine()


def validate_trade(trade_order: Dict[str, Any]) -> Dict[str, Any]:
    """Helper function matching specification."""
    return rule_engine.validate_trade(trade_order)
