"""Experiment 9: Dual Learning System.
Combines:
A. Supervised Perceptron for high-speed liquidity classification (Inputs: spread, volume).
B. Unsupervised K-Means clustering for market regime discovery.
"""

import numpy as np
from typing import Dict, Any
from sklearn.cluster import KMeans
import logging

logger = logging.getLogger("omniquant.dual_neural_net")


class LiquidityPerceptron:
    """Supervised single-layer Perceptron for market liquidity binary classification.
    
    Inputs:
        - normalized spread (lower is usually higher liquidity)
        - normalized volume (higher is usually higher liquidity)
    Output:
        - 1: High Liquidity
        - 0: Low Liquidity
    """

    def __init__(self, learning_rate: float = 0.05, max_epochs: int = 100):
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        # 2 features: [spread, volume] + 1 bias
        self.weights = np.array([-1.5, 1.8], dtype=np.float64)  # Intuitive init: negative for spread, positive for volume
        self.bias = 0.0
        self.trained = False

    def _activation(self, z: np.ndarray) -> np.ndarray:
        """Heaviside unit step function."""
        return np.where(z >= 0.0, 1, 0)

    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Trains the perceptron on feature matrix X (N, 2) and target vector y (N,)."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int32)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("Perceptron training data must be a non-empty 2D matrix")
        n_samples, n_features = X.shape

        if n_features != 2:
            raise ValueError(f"Perceptron expects 2 features (spread, volume), got {n_features}")
        if y.shape != (n_samples,) or not np.isin(y, [0, 1]).all():
            raise ValueError("Targets must contain one binary label (0 or 1) per sample")
        if not np.isfinite(X).all():
            raise ValueError("Perceptron features must be finite")

        # Initialize randomized weights if starting fresh
        self.weights = np.array([-1.0, 1.0], dtype=np.float64)
        self.bias = 0.0
        errors_history = []

        for epoch in range(self.max_epochs):
            errors = 0
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = 1 if linear_output >= 0.0 else 0
                update = self.learning_rate * (y[idx] - y_predicted)
                if update != 0.0:
                    self.weights += update * x_i
                    self.bias += update
                    errors += 1
            errors_history.append(errors)
            if errors == 0:
                break

        self.trained = True
        return {
            "epochs_run": epoch + 1,
            "final_errors": errors_history[-1],
            "weights": self.weights.tolist(),
            "bias": float(self.bias)
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts liquidity class for input feature array."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[1] != 2 or not np.isfinite(X).all():
            raise ValueError("Prediction input must be finite with 2 features (spread, volume)")
        linear_output = np.dot(X, self.weights) + self.bias
        return self._activation(linear_output)

    def classify_liquidity(self, spread: float, volume: float) -> Dict[str, Any]:
        """Inference helper for a single spread and volume pair."""
        pred = int(self.predict(np.array([[spread, volume]]))[0])
        label = "High Liquidity" if pred == 1 else "Low Liquidity"
        return {
            "prediction": pred,
            "label": label,
            "spread": spread,
            "volume": volume
        }


class MarketRegimeClustering:
    """Unsupervised K-Means clustering for market regime discovery.
    
    Regimes:
        Cluster 0: Low Volatility / Range-bound
        Cluster 1: Normal / Steady Trend
        Cluster 2: High Volatility / Turbulent Breakout
    """

    def __init__(self, n_clusters: int = 3, random_state: int = 42):
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2")
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        self.fitted = False
        self.cluster_labels = {
            0: "Low Volatility",
            1: "Normal",
            2: "High Volatility"
        }

    def fit(self, feature_matrix: np.ndarray) -> None:
        """Fits KMeans on multi-dimensional market feature vectors.
        Features typically include: [returns, volatility, volume, spread].
        """
        X = np.asarray(feature_matrix, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < self.n_clusters or X.shape[1] == 0:
            raise ValueError(f"Need at least {self.n_clusters} samples to cluster, got {len(X)}")
        if not np.isfinite(X).all():
            raise ValueError("Clustering features must be finite")

        self.kmeans.fit(X)
        self.fitted = True

        # Sort clusters by average volatility / second column if multi-column to keep consistent semantic meaning
        centers = self.kmeans.cluster_centers_
        if centers.shape[1] >= 2:
            vol_col = 1
            sorted_indices = np.argsort(centers[:, vol_col])
            # Mapping from original cluster index to sorted semantic cluster (0=Low, 1=Normal, 2=High)
            self._remapping = {old_idx: new_idx for new_idx, old_idx in enumerate(sorted_indices)}
        else:
            self._remapping = {i: i for i in range(self.n_clusters)}
        semantic_labels = ("Low Volatility", "Normal", "High Volatility")
        self._labels_by_regime = {
            regime: semantic_labels[min(regime, 2)] for regime in range(self.n_clusters)
        }

    def predict_regime(self, features: np.ndarray) -> Dict[str, Any]:
        """Assigns market feature vector to regime cluster."""
        X = np.asarray(features, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[0] != 1 or X.shape[1] == 0:
            raise ValueError("Regime prediction requires one non-empty feature vector")
        if self.fitted and X.shape[1] != self.kmeans.n_features_in_:
            raise ValueError("Regime prediction feature count differs from the fitted model")
        if not np.isfinite(X).all():
            raise ValueError("Regime prediction features must be finite")

        if not self.fitted:
            # Deterministic fallback when not explicitly fitted
            vol = float(X[0, 1]) if X.shape[1] > 1 else float(X[0, 0])
            if vol < 0.015:
                regime = 0
            elif vol < 0.035:
                regime = 1
            else:
                regime = 2
            return {
                "regime": regime,
                "label": self.cluster_labels[regime],
                "confidence": 0.85
            }

        raw_cluster = int(self.kmeans.predict(X)[0])
        regime = self._remapping.get(raw_cluster, raw_cluster)
        return {
            "regime": regime,
            "label": self._labels_by_regime.get(regime, f"Regime {regime}"),
            "confidence": 0.95
        }
