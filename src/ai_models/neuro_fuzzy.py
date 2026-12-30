"""Experiments 6, 7, 8: Continuous Fuzzy, Multi-Asset FIS, and Hybrid Neuro-Fuzzy System.

Experiment 6: Continuous Fuzzy Logic Controller (RSI, MACD, Volatility -> Allocation in [0, 1]).
Experiment 7: Multi-Asset Fuzzy Inference System (Normalizes across assets, sum <= 1.0).
Experiment 8: Hybrid Neuro-Fuzzy System (PyTorch ANN adjusts fuzzy rules & weights).
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
import logging

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logger = logging.getLogger("omniquant.neuro_fuzzy")


# ---------------------------------------------------------------------------
# Technical Indicator Calculation Engine
# ---------------------------------------------------------------------------

def calculate_rsi(prices: np.ndarray, period: int = 14) -> float:
    """Calculates Relative Strength Index (RSI) for a 1D price series."""
    prices = np.asarray(prices, dtype=np.float64)
    if prices.ndim != 1 or period < 1 or not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("prices must be a finite positive 1D series and period must be positive")
    if len(prices) < period + 1:
        return 50.0  # Neutral default

    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0 else 50.0

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return float(np.clip(rsi, 0.0, 100.0))


def calculate_macd(
    prices: np.ndarray,
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9
) -> Tuple[float, float, float]:
    """Calculates MACD Line, Signal Line, and MACD Histogram."""
    prices = np.asarray(prices, dtype=np.float64)
    if prices.ndim != 1 or not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("prices must be a finite positive 1D series")
    if min(fast_period, slow_period, signal_period) < 1 or fast_period >= slow_period:
        raise ValueError("MACD periods must be positive and fast_period must be below slow_period")
    if len(prices) < slow_period + signal_period:
        return 0.0, 0.0, 0.0

    series = pd.Series(prices)
    ema_fast = series.ewm(span=fast_period, adjust=False).mean()
    ema_slow = series.ewm(span=slow_period, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal_period, adjust=False).mean()
    hist = macd_line - signal_line

    return float(macd_line.iloc[-1]), float(signal_line.iloc[-1]), float(hist.iloc[-1])


def calculate_rolling_volatility(prices: np.ndarray, window: int = 20) -> float:
    """Calculates rolling annualized/standard deviation of returns."""
    prices = np.asarray(prices, dtype=np.float64)
    if prices.ndim != 1 or window < 2 or not np.isfinite(prices).all() or np.any(prices <= 0):
        raise ValueError("prices must be a finite positive 1D series and window must be at least 2")
    if len(prices) < window:
        return 0.015  # Nominal fallback
    returns = np.diff(prices) / prices[:-1]
    vol = np.std(returns[-window:])
    return float(max(vol, 1e-5))


# ---------------------------------------------------------------------------
# Experiment 6: Continuous Fuzzy Logic Controller
# ---------------------------------------------------------------------------

def _gaussian_membership(x: float, mean: float, sigma: float) -> float:
    """Continuous Gaussian fuzzy membership function."""
    return float(np.exp(-0.5 * ((x - mean) / max(sigma, 1e-4)) ** 2))


def _triangular_membership(x: float, a: float, b: float, c: float) -> float:
    """Continuous Triangular fuzzy membership function."""
    if x <= a or x >= c:
        return 0.0
    if a < x <= b:
        return float((x - a) / max(b - a, 1e-4))
    return float((c - x) / max(c - b, 1e-4))


class ContinuousFuzzyController:
    """Fuzzy Inference System using smooth continuous Gaussian/Triangular membership curves.
    
    Inputs:
        - RSI: Oversold (<30), Neutral (30-70), Overbought (>70)
        - MACD Histogram: Bearish (<0), Neutral (~0), Bullish (>0)
        - Rolling Volatility: Low, Medium, High
    Output:
        - Allocation Score: [0.0, 1.0]
    """

    def __init__(self):
        # Default membership centers and sigmas
        self.rsi_params = {
            "oversold": (25.0, 8.0),
            "neutral": (50.0, 10.0),
            "overbought": (75.0, 8.0)
        }
        self.vol_params = {
            "low": 0.010,
            "medium": 0.025,
            "high": 0.050
        }
        self.vol_scale = 1.0

    def compute_allocation(
        self,
        rsi: float,
        macd_hist: float,
        volatility: float
    ) -> float:
        """Evaluates fuzzy rules and returns defuzzified allocation score in [0.0, 1.0]."""
        if not np.isfinite([rsi, macd_hist, volatility]).all() or volatility < 0:
            raise ValueError("Fuzzy inputs must be finite and volatility must be non-negative")
        rsi = float(np.clip(rsi, 0.0, 100.0))
        # 1. Fuzzification
        mu_rsi_oversold = _gaussian_membership(rsi, self.rsi_params["oversold"][0], self.rsi_params["oversold"][1])
        mu_rsi_neutral = _gaussian_membership(rsi, self.rsi_params["neutral"][0], self.rsi_params["neutral"][1])
        mu_rsi_overbought = _gaussian_membership(rsi, self.rsi_params["overbought"][0], self.rsi_params["overbought"][1])

        mu_macd_bullish = 1.0 / (1.0 + np.exp(-1.5 * macd_hist))
        mu_macd_bearish = 1.0 - mu_macd_bullish

        mu_vol_low = _gaussian_membership(volatility, self.vol_params["low"], 0.008 * self.vol_scale)
        mu_vol_high = 1.0 - _gaussian_membership(volatility, self.vol_params["low"], 0.015 * self.vol_scale)

        # 2. Rule Evaluation
        # Rule 1: Oversold RSI + Bullish MACD + Low Vol -> Strong Buy (weight 0.95)
        r1_activation = min(mu_rsi_oversold, mu_macd_bullish) * (1.0 - 0.5 * mu_vol_high)
        r1_consequent = 0.95

        # Rule 2: Neutral RSI + Bullish MACD -> Moderate Buy (weight 0.65)
        r2_activation = min(mu_rsi_neutral, mu_macd_bullish)
        r2_consequent = 0.65

        # Rule 3: Neutral RSI + Bearish MACD -> Low Allocation (weight 0.30)
        r3_activation = min(mu_rsi_neutral, mu_macd_bearish)
        r3_consequent = 0.30

        # Rule 4: Overbought RSI -> Defensive / Minimal (weight 0.05)
        r4_activation = mu_rsi_overbought
        r4_consequent = 0.05

        # 3. Defuzzification (Weighted Centroid / Sugeno average)
        numerator = (
            r1_activation * r1_consequent +
            r2_activation * r2_consequent +
            r3_activation * r3_consequent +
            r4_activation * r4_consequent
        )
        denominator = r1_activation + r2_activation + r3_activation + r4_activation

        if denominator < 1e-6:
            allocation = 0.35  # Neutral baseline
        else:
            allocation = numerator / denominator

        # Volatility penalty dampening
        volatility_penalty = 0.25 / (1.0 + np.exp(-np.clip((volatility - 0.04) * 100.0, -60.0, 60.0)))
        allocation *= 1.0 - volatility_penalty

        return float(np.clip(allocation, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Experiment 7: Multi-Asset Fuzzy Inference System
# ---------------------------------------------------------------------------

class MultiAssetFIS:
    """Computes and normalizes fuzzy allocations across multiple portfolio assets.
    Enforces sum(allocations) <= 1.0.
    """

    def __init__(self):
        self.single_fis = ContinuousFuzzyController()

    def allocate_portfolio(
        self,
        asset_metrics: Dict[str, Dict[str, float]],
        max_total_exposure: float = 0.90
    ) -> Dict[str, float]:
        """Calculates normalized weights for all assets.
        
        Args:
            asset_metrics: Dict mapping symbol -> {"rsi": float, "macd_hist": float, "volatility": float}
            max_total_exposure: Cap on sum of weights (leaves room for min cash reserve)
        Returns:
            Dict mapping symbol -> normalized allocation weight
        """
        if not np.isfinite(max_total_exposure) or not 0 <= max_total_exposure <= 1:
            raise ValueError("max_total_exposure must be between 0 and 1")
        raw_allocations: Dict[str, float] = {}

        for symbol, metrics in asset_metrics.items():
            rsi = metrics.get("rsi", 50.0)
            macd_hist = metrics.get("macd_hist", 0.0)
            vol = metrics.get("volatility", 0.02)
            if not np.isfinite([rsi, macd_hist, vol]).all():
                raise ValueError(f"Metrics for {symbol} must be finite")
            raw_allocations[symbol] = self.single_fis.compute_allocation(rsi, macd_hist, vol)

        total_raw = sum(raw_allocations.values())
        if total_raw == 0.0:
            return {sym: 0.0 for sym in asset_metrics}

        # Normalize allocations so that sum <= max_total_exposure
        normalized_allocations: Dict[str, float] = {}
        scaling = min(1.0, max_total_exposure / total_raw)

        for sym, raw_val in raw_allocations.items():
            normalized_allocations[sym] = round(raw_val * scaling, 4)

        return normalized_allocations


# ---------------------------------------------------------------------------
# Experiment 8: Hybrid Neuro-Fuzzy System (PyTorch ANN + FIS)
# ---------------------------------------------------------------------------

if HAS_TORCH:
    class RegimeAdjustmentANN(nn.Module):
        """Neural network that predicts fuzzy parameter adjustments from market features.
        Features: [returns, spread, volume, volatility, momentum] -> [rsi_bias, vol_scale]
        """
        def __init__(self, input_dim: int = 5):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, 16),
                nn.ReLU(),
                nn.Linear(16, 8),
                nn.ReLU(),
                nn.Linear(8, 2)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


class HybridNeuroFuzzy:
    """Integrates PyTorch ANN with Continuous Fuzzy Controller."""

    def __init__(self):
        self.fuzzy_controller = ContinuousFuzzyController()
        self.feature_mean = np.zeros(5, dtype=np.float32)
        self.feature_scale = np.ones(5, dtype=np.float32)
        self.numpy_weights: Optional[np.ndarray] = None
        self.numpy_bias: Optional[np.ndarray] = None
        if HAS_TORCH:
            self.model = RegimeAdjustmentANN()
            self.optimizer = optim.Adam(self.model.parameters(), lr=0.01)
            self.criterion = nn.MSELoss()
        else:
            self.model = None

    def train(self, X_features: np.ndarray, y_targets: np.ndarray, epochs: int = 20) -> List[float]:
        """Trains the ANN and returns loss history showing measurable loss reduction."""
        X_features = np.asarray(X_features, dtype=np.float32)
        y_targets = np.asarray(y_targets, dtype=np.float32)
        if X_features.ndim != 2 or X_features.shape[1] != 5 or X_features.shape[0] == 0:
            raise ValueError("Training features must be a non-empty (samples, 5) matrix")
        if y_targets.shape != (X_features.shape[0], 2):
            raise ValueError("Training targets must have shape (samples, 2)")
        if not np.isfinite(X_features).all() or not np.isfinite(y_targets).all() or epochs < 1:
            raise ValueError("Training data must be finite and epochs must be positive")
        self.feature_mean = X_features.mean(axis=0)
        self.feature_scale = np.maximum(X_features.std(axis=0), 1e-6)
        X_features = (X_features - self.feature_mean) / self.feature_scale

        if not HAS_TORCH:
            logger.warning("PyTorch is unavailable; training a NumPy linear fallback")
            weights = np.zeros((5, 2), dtype=np.float32)
            bias = np.zeros(2, dtype=np.float32)
            losses = []
            for _ in range(epochs):
                error = X_features @ weights + bias - y_targets
                losses.append(float(np.mean(error ** 2)))
                weights -= 0.05 * (2.0 / len(X_features)) * X_features.T @ error
                bias -= 0.05 * (2.0 / len(X_features)) * error.sum(axis=0)
            self.numpy_weights, self.numpy_bias = weights, bias
            return losses

        X_tensor = torch.tensor(X_features, dtype=torch.float32)
        y_tensor = torch.tensor(y_targets, dtype=torch.float32)

        losses = []
        self.model.train()
        for _ in range(epochs):
            self.optimizer.zero_grad()
            outputs = self.model(X_tensor)
            loss = self.criterion(outputs, y_tensor)
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.item()))

        return losses

    def predict_adjustments(self, features: np.ndarray) -> Tuple[float, float]:
        """Predicts fuzzy parameter offsets."""
        features = np.asarray(features, dtype=np.float32)
        if features.shape != (5,) or not np.isfinite(features).all():
            raise ValueError("Prediction requires 5 finite market features")
        normalized = (features - self.feature_mean) / self.feature_scale
        if not HAS_TORCH or self.model is None:
            # Deterministic calculation fallback
            if self.numpy_weights is not None and self.numpy_bias is not None:
                values = normalized @ self.numpy_weights + self.numpy_bias
                return float(values[0]), float(values[1])
            return float(np.sin(features[0]) * 5.0), float(1.0 + features[3] * 2.0)

        self.model.eval()
        with torch.no_grad():
            feat_tensor = torch.tensor(normalized, dtype=torch.float32).unsqueeze(0)
            preds = self.model(feat_tensor).squeeze(0).numpy()
            return float(preds[0]), float(preds[1])

    def update_fuzzy_parameters(self, rsi_bias: float, vol_scale: float) -> None:
        """Modifies fuzzy controller's membership parameters based on ANN output."""
        base_oversold = 25.0 + np.clip(rsi_bias, -10.0, 10.0)
        base_overbought = 75.0 + np.clip(rsi_bias, -10.0, 10.0)
        self.fuzzy_controller.rsi_params["oversold"] = (base_oversold, 8.0)
        self.fuzzy_controller.rsi_params["overbought"] = (base_overbought, 8.0)
        self.fuzzy_controller.vol_scale = float(np.clip(vol_scale, 0.25, 4.0))

    def compute_neuro_fuzzy_allocation(
        self,
        rsi: float,
        macd_hist: float,
        volatility: float,
        features: np.ndarray
    ) -> float:
        """Full pipeline: Features -> ANN -> Update Fuzzy Params -> Defuzzified Allocation."""
        rsi_bias, vol_scale = self.predict_adjustments(features)
        self.update_fuzzy_parameters(rsi_bias, vol_scale)
        return self.fuzzy_controller.compute_allocation(rsi, macd_hist, volatility)
