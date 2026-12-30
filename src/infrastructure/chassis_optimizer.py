"""Experiment 4: 3x3 Server-Chassis State-Space Layout Optimizer.
Optimizes server blade allocation on a 3x3 chassis grid:
[0][1][2]
[3][4][5]
[6][7][8]
Center slot is [1][1] (index 4).

Objective:
- Minimize cable distance between connected/high-traffic blades
- Place highest-traffic / heavy-load compute blades closest to center [1][1]
- Enhance thermal/airflow dissipation and reduce communication latency
Implements a greedy weighted-distance-to-center heuristic.
"""

import math
import random
from typing import List, Dict, Tuple, Any, Optional
import logging

logger = logging.getLogger("omniquant.chassis_optimizer")

# Default 9 Server Blades with relative load/traffic profiles (1.0 to 10.0 scale)
DEFAULT_SERVER_BLADES = [
    {"id": "SRV_EXEC_01", "name": "Execution Core 1", "traffic_weight": 9.8},
    {"id": "SRV_EXEC_02", "name": "Execution Core 2", "traffic_weight": 9.5},
    {"id": "SRV_RISK_01", "name": "Risk Gate Engine", "traffic_weight": 8.7},
    {"id": "SRV_FEED_01", "name": "Market Feed Arbiter", "traffic_weight": 8.2},
    {"id": "SRV_DB_01",   "name": "Tick Store DB", "traffic_weight": 6.5},
    {"id": "SRV_AI_01",   "name": "FinBERT / Model Server", "traffic_weight": 5.8},
    {"id": "SRV_TELE_01", "name": "Telemetry Node", "traffic_weight": 3.4},
    {"id": "SRV_GW_01",   "name": "Payment Gateway Link", "traffic_weight": 4.1},
    {"id": "SRV_MGMT_01", "name": "Out-of-band Mgmt", "traffic_weight": 1.2},
]


def slot_to_coordinates(slot_index: int) -> Tuple[int, int]:
    """Converts a 1D index (0..8) to 2D grid coordinates (row, col) in a 3x3 grid."""
    return (slot_index // 3, slot_index % 3)


def manhattan_distance(coord1: Tuple[int, int], coord2: Tuple[int, int]) -> int:
    """Computes Manhattan distance between two coordinates."""
    return abs(coord1[0] - coord2[0]) + abs(coord1[1] - coord2[1])


def evaluate_chassis_cost(
    grid: List[Dict[str, Any]],
    center_index: int = 4
) -> Tuple[float, float]:
    """Computes chassis arrangement cost and average latency.
    
    Cost Function:
      J = sum_{i=0..8} (traffic_weight_i * dist(coord_i, center))
    Lower cost is superior.
    Returns:
      (total_cost, average_latency_ms)
    """
    center_coord = slot_to_coordinates(center_index)
    total_weighted_dist = 0.0
    total_weight = 0.0

    for idx, blade in enumerate(grid):
        coord = slot_to_coordinates(idx)
        dist = manhattan_distance(coord, center_coord)
        weight = blade.get("traffic_weight", 1.0)
        total_weighted_dist += weight * dist
        total_weight += weight

    avg_latency_ms = 0.5 + (total_weighted_dist / max(total_weight, 1.0)) * 0.4
    return round(total_weighted_dist, 4), round(avg_latency_ms, 4)


def optimize_chassis_layout(
    blades: Optional[List[Dict[str, Any]]] = None,
    max_iterations: int = 1000,
    initial_temp: float = 100.0,
    cooling_rate: float = 0.98,
    seed: int = 42
) -> Dict[str, Any]:
    """Greedy heuristic state-space assignment for the 3x3 chassis.

    Since the objective is a weighted distance to the center, assigning the
    largest traffic weights to the slots with the smallest center distance is
    optimal for this model. ``seed`` and annealing-related arguments remain in
    the public signature for compatibility with existing demos and callers.
    
    Returns:
        {
            "grid": List[Dict[str, Any]],
            "score": float,
            "average_latency": float,
            "improvement_percent": float
        }
    """
    del seed, initial_temp, cooling_rate, max_iterations
    initial_grid = list(blades if blades is not None else DEFAULT_SERVER_BLADES)
    if len(initial_grid) != 9:
        raise ValueError(f"Chassis optimizer requires exactly 9 blades, got {len(initial_grid)}")
    for blade in initial_grid:
        weight = blade.get("traffic_weight", 1.0)
        if not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ValueError("Each blade traffic_weight must be a finite non-negative number")

    initial_cost, initial_latency = evaluate_chassis_cost(initial_grid)
    slot_order = sorted(range(9), key=lambda slot: (manhattan_distance(slot_to_coordinates(slot), (1, 1)), slot))
    blade_order = sorted(initial_grid, key=lambda blade: blade.get("traffic_weight", 1.0), reverse=True)
    best_grid: List[Dict[str, Any]] = [{} for _ in range(9)]
    for slot, blade in zip(slot_order, blade_order):
        best_grid[slot] = blade

    final_cost, final_latency = evaluate_chassis_cost(best_grid)
    improvement = max(0.0, ((initial_cost - final_cost) / max(initial_cost, 1e-5)) * 100.0)

    return {
        "grid": best_grid,
        "score": final_cost,
        "average_latency": final_latency,
        "improvement_percent": round(improvement, 2),
        "initial_score": initial_cost,
        "initial_latency": initial_latency
    }
