"""Experiment 3: BFS and DFS Digital Payment Gateway Router.
Models payment gateway networks as directed graphs with latency weights.
Implements Breadth-First Search (minimum-hop) and Depth-First Search with cycle avoidance.
"""

from collections import deque
from typing import Dict, List, Any, Optional, Set
import logging

logger = logging.getLogger("omniquant.graph_router")

# Default Payment Gateway Network topology (Source -> Intermediate Hubs -> Exchange/Clearing)
# Edge values represent latency in milliseconds
DEFAULT_GATEWAY_NETWORK: Dict[str, Dict[str, float]] = {
    "CLIENT_GW": {"NYC_EDGE": 1.2, "LDN_EDGE": 35.4},
    "NYC_EDGE": {"EQUINIX_NY4": 0.8, "CHICAGO_CME": 14.5},
    "LDN_EDGE": {"LDN_LSE": 1.1, "EQUINIX_NY4": 34.0},
    "CHICAGO_CME": {"EXCHANGE_CORE": 1.5, "CLEARING_HOUSE": 2.2},
    "EQUINIX_NY4": {"EXCHANGE_CORE": 0.4, "CLEARING_HOUSE": 1.0},
    "LDN_LSE": {"CLEARING_HOUSE": 36.0},
    "EXCHANGE_CORE": {"CLEARING_HOUSE": 0.5},
    "CLEARING_HOUSE": {},
    "ISOLATED_NODE": {}  # For testing unreachable node scenarios
}


def _calculate_total_latency(graph: Dict[str, Dict[str, float]], path: List[str]) -> float:
    """Calculates sum of latencies across consecutive nodes along the path."""
    if len(path) <= 1:
        return 0.0
    total = 0.0
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        total += graph.get(u, {}).get(v, 0.0)
    return round(total, 4)


def find_path_bfs(
    graph: Dict[str, Dict[str, float]],
    source: str,
    target: str
) -> Dict[str, Any]:
    """Finds the shortest hop path from source to target using Breadth-First Search.
    
    Guarantees minimum-hop path exploration.
    
    Returns:
        {
            "path": List[str],
            "hop_count": int,
            "latency_ms": float,
            "found": bool
        }
    """
    if source not in graph or target not in graph:
        return {"path": [], "hop_count": 0, "latency_ms": 0.0, "found": False}

    if source == target:
        return {"path": [source], "hop_count": 0, "latency_ms": 0.0, "found": True}

    queue = deque([[source]])
    visited: Set[str] = {source}

    while queue:
        current_path = queue.popleft()
        node = current_path[-1]

        for neighbor in graph.get(node, {}):
            if neighbor not in visited:
                new_path = list(current_path) + [neighbor]
                if neighbor == target:
                    latency = _calculate_total_latency(graph, new_path)
                    return {
                        "path": new_path,
                        "hop_count": len(new_path) - 1,
                        "latency_ms": latency,
                        "found": True
                    }
                visited.add(neighbor)
                queue.append(new_path)

    return {"path": [], "hop_count": 0, "latency_ms": 0.0, "found": False}


def find_path_dfs(
    graph: Dict[str, Dict[str, float]],
    source: str,
    target: str
) -> Dict[str, Any]:
    """Finds a valid directed path from source to target using Depth-First Search.
    
    Implemented iteratively with an explicit stack to prevent recursion depth exhaustion
    and cycles.
    
    Returns:
        {
            "path": List[str],
            "hop_count": int,
            "latency_ms": float,
            "found": bool
        }
    """
    if source not in graph or target not in graph:
        return {"path": [], "hop_count": 0, "latency_ms": 0.0, "found": False}

    if source == target:
        return {"path": [source], "hop_count": 0, "latency_ms": 0.0, "found": True}

    # Stack holds (current_node, current_path, visited_nodes_in_path)
    stack = [(source, [source], {source})]

    while stack:
        node, path, path_visited = stack.pop()

        for neighbor in graph.get(node, {}):
            if neighbor == target:
                final_path = path + [neighbor]
                latency = _calculate_total_latency(graph, final_path)
                return {
                    "path": final_path,
                    "hop_count": len(final_path) - 1,
                    "latency_ms": latency,
                    "found": True
                }

            if neighbor not in path_visited:
                new_path_visited = set(path_visited)
                new_path_visited.add(neighbor)
                stack.append((neighbor, path + [neighbor], new_path_visited))

    return {"path": [], "hop_count": 0, "latency_ms": 0.0, "found": False}
