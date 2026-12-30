"""Experiment 5: Dark-Pool Adversarial Block Execution Engine using Minimax.
Implements a 2-ply Minimax game tree:
- Maximizer (Trading Agent):
    Splits large block orders into optimal child slices to minimize slippage and adverse selection.
- Minimizer (Adversary Market Maker / Predatory HFT):
    Detects order footprints, widens the spread, and imposes market impact.

Invariant constraint:
  sum(slice_schedule) == total_shares
"""

from typing import List, Dict, Any, Tuple
import logging
import math

logger = logging.getLogger("omniquant.dark_pool")


class DarkPoolMinimaxEngine:
    """Two-ply Minimax algorithm for optimal child order slice scheduling."""

    def __init__(self, max_slices: int = 4, alpha_impact: float = 0.00015):
        if not isinstance(max_slices, int) or max_slices < 1:
            raise ValueError("max_slices must be a positive integer")
        if not math.isfinite(alpha_impact) or alpha_impact < 0:
            raise ValueError("alpha_impact must be finite and non-negative")
        self.max_slices = max_slices
        self.alpha_impact = alpha_impact
        self._spread = 0.02

    def _evaluate_state(
        self,
        slice_schedule: List[int],
        adversary_leakage_action: float
    ) -> float:
        """Utility / Cost function for leaf node.
        Maximizer wants to minimize total execution penalty (or maximize negative penalty).
        Penalty = sum(slice_i * (base_spread + alpha_impact * (slice_i + adversary_leakage_penalty)))
        """
        penalty = 0.0
        for s in slice_schedule:
            # Superlinear market impact in slice size (exponent 1.35)
            slippage = s * self._spread / 2.0 + self.alpha_impact * (s ** 1.35)
            # Adversary detection penalizes larger footprints
            adversary_cost = s * adversary_leakage_action * 0.02
            penalty += slippage + adversary_cost
        return -penalty  # Maximizer seeks to maximize negative penalty

    def _generate_candidate_partitions(self, total_shares: int) -> List[List[int]]:
        """Generates realistic order slice distributions summing exactly to total_shares."""
        if not isinstance(total_shares, int):
            raise TypeError("total_shares must be an integer number of shares")
        if total_shares <= 0:
            return [[0]]
        if total_shares < self.max_slices or self.max_slices == 1:
            return [[total_shares]]

        n = self.max_slices
        positions = list(range(n))
        front_weights = [float(n - i) for i in positions]
        back_weights = list(reversed(front_weights))
        midpoint = (n - 1) / 2.0
        bell_weights = [max(1.0, n - abs(i - midpoint) * 1.5) for i in positions]

        def apportion(weights: List[float]) -> List[int]:
            total_weight = sum(weights)
            parts = [int(total_shares * weight / total_weight) for weight in weights]
            remainder = total_shares - sum(parts)
            for index in range(remainder):
                parts[index % n] += 1
            return parts

        candidates = [apportion([1.0] * n), apportion(front_weights),
                      apportion(back_weights), apportion(bell_weights)]

        # Validate invariant for all candidates
        valid_candidates = []
        for cand in candidates:
            if sum(cand) == total_shares and all(x >= 0 for x in cand):
                valid_candidates.append(cand)

        return valid_candidates if valid_candidates else [[total_shares]]

    def schedule_block_execution(
        self,
        total_shares: int,
        bid_ask_spread: float = 0.02
    ) -> Dict[str, Any]:
        """Runs 2-ply Minimax to select optimal child slice schedule.
        
        Returns:
            {
                "slice_schedule": List[int],
                "total_shares": int,
                "expected_penalty": float,
                "strategy": str
            }
        """
        if total_shares <= 0:
            return {
                "slice_schedule": [],
                "total_shares": 0,
                "expected_penalty": 0.0,
                "strategy": "EMPTY"
            }
        if not math.isfinite(bid_ask_spread) or bid_ask_spread < 0:
            raise ValueError("bid_ask_spread must be finite and non-negative")
        self._spread = bid_ask_spread

        candidates = self._generate_candidate_partitions(total_shares)
        # Adversary actions: detection sensitivity levels [Low, Med, High predatory response]
        adversary_actions = [0.2, 0.6, 1.0]

        best_schedule = candidates[0]
        max_utility = float("-inf")

        # Ply 1: Maximizer explores slice schedules
        for cand in candidates:
            # Ply 2: Minimizer chooses worst-case adversarial response
            min_cand_utility = float("inf")
            for adv_act in adversary_actions:
                utility = self._evaluate_state(cand, adv_act)
                if utility < min_cand_utility:
                    min_cand_utility = utility

            if min_cand_utility > max_utility:
                max_utility = min_cand_utility
                best_schedule = cand

        # Guarantee invariant
        assert sum(best_schedule) == total_shares, f"Invariant violated: sum={sum(best_schedule)} != {total_shares}"

        return {
            "slice_schedule": best_schedule,
            "total_shares": total_shares,
            "expected_penalty": round(abs(max_utility), 4),
            "slices_count": len(best_schedule),
            "strategy": "MINIMAX_OPTIMAL"
        }
