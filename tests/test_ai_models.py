"""TC-04 through TC-10: Test Suite for AI Models and Soft Computing Modules.
Tests:
- TC-04: Declarative Logic Rule Engine
- TC-05: Continuous Fuzzy Controller
- TC-06: Neuro-Fuzzy Training & Adjustment
- TC-07: Supervised Perceptron Liquidity Classification
- TC-08: Unsupervised KMeans Regime Discovery
- TC-09: FinBERT Sentiment Scoring
- TC-10: Sentiment Staleness and TTL Cache Expiry
"""

import time
import numpy as np
import pytest
from src.ai_models.logic_engine import DeclarativeRuleEngine, validate_trade
from src.ai_models.dual_neural_net import LiquidityPerceptron, MarketRegimeClustering
from src.ai_models.neuro_fuzzy import (
    calculate_rsi,
    calculate_macd,
    calculate_rolling_volatility,
    ContinuousFuzzyController,
    MultiAssetFIS,
    HybridNeuroFuzzy
)
from src.ai_models.finbert_nlp import FinBERTSentimentAnalyzer


# ---------------------------------------------------------------------------
# TC-04: Declarative Logic Engine Tests
# ---------------------------------------------------------------------------

def test_tc04_logic_engine_rules():
    """TC-04: Validate trade rule engine for position cap, cash reserve, and kill switches."""
    engine = DeclarativeRuleEngine(max_position_pct=0.25, min_cash_pct=0.10)

    # Valid trade: $10,000 equity, $5,000 cash, buy $2,000 (20% of equity, remaining cash $3,000 = 30%)
    valid_order = {
        "symbol": "AAPL",
        "side": "BUY",
        "quantity": 10.0,
        "price": 200.0,
        "portfolio_equity": 10000.0,
        "portfolio_cash": 5000.0,
        "current_position_value": 0.0,
        "circuit_breaker_active": False,
        "killswitch_active": False
    }
    res = engine.validate_trade(valid_order)
    assert res["approved"] is True
    assert len(res["violations"]) == 0

    # Violation 1: Max Position Exceeded (> 25% of equity)
    too_large_order = dict(valid_order, quantity=15.0)  # $3,000 is 30%
    res_large = engine.validate_trade(too_large_order)
    assert res_large["approved"] is False
    assert any("Max Position Violation" in v for v in res_large["violations"])

    # Violation 2: Cash drops below 10% reserve
    cash_starved_order = dict(valid_order, portfolio_cash=2100.0)  # Remaining cash would be $100 < $1000 min
    res_cash = engine.validate_trade(cash_starved_order)
    assert res_cash["approved"] is False
    assert any("Min Cash Violation" in v for v in res_cash["violations"])

    # Violation 3: Emergency Kill Switch Active
    killed_order = dict(valid_order, killswitch_active=True)
    res_killed = engine.validate_trade(killed_order)
    assert res_killed["approved"] is False
    assert any("Emergency Kill Switch" in v for v in res_killed["violations"])

    # Violation 4: Circuit Breaker Active
    cb_order = dict(valid_order, circuit_breaker_active=True)
    res_cb = engine.validate_trade(cb_order)
    assert res_cb["approved"] is False
    assert any("Circuit Breaker" in v for v in res_cb["violations"])


# ---------------------------------------------------------------------------
# TC-05: Continuous Fuzzy Controller & Indicators
# ---------------------------------------------------------------------------

def test_tc05_fuzzy_controller_and_indicators():
    """TC-05: Continuous Fuzzy Controller smoothly outputs allocation in [0, 1]."""
    # Technical indicator tests
    prices = np.linspace(100.0, 150.0, 50)
    rsi = calculate_rsi(prices)
    assert 50.0 <= rsi <= 100.0, "Uptrend should have high RSI"

    macd_line, sig_line, hist = calculate_macd(prices)
    assert isinstance(macd_line, float)
    assert isinstance(hist, float)

    vol = calculate_rolling_volatility(prices)
    assert vol > 0.0

    # Fuzzy controller tests
    fis = ContinuousFuzzyController()
    # Oversold RSI + Bullish MACD + Low Vol -> Expect High Allocation
    high_alloc = fis.compute_allocation(rsi=20.0, macd_hist=1.5, volatility=0.01)
    # Overbought RSI + Bearish MACD -> Expect Low Allocation
    low_alloc = fis.compute_allocation(rsi=85.0, macd_hist=-1.5, volatility=0.04)

    assert 0.0 <= high_alloc <= 1.0
    assert 0.0 <= low_alloc <= 1.0
    assert high_alloc > low_alloc, "Oversold bullish setup must yield higher allocation than overbought bearish setup"

    # Multi-Asset FIS normalization
    multi_fis = MultiAssetFIS()
    metrics = {
        "AAPL": {"rsi": 25.0, "macd_hist": 1.2, "volatility": 0.012},
        "MSFT": {"rsi": 45.0, "macd_hist": 0.5, "volatility": 0.015},
        "TSLA": {"rsi": 80.0, "macd_hist": -1.0, "volatility": 0.045}
    }
    allocations = multi_fis.allocate_portfolio(metrics, max_total_exposure=0.85)
    assert sum(allocations.values()) <= 0.85 + 1e-4
    assert allocations["AAPL"] > allocations["TSLA"]


# ---------------------------------------------------------------------------
# TC-06: Neuro-Fuzzy Training & Adjustment
# ---------------------------------------------------------------------------

def test_tc06_neuro_fuzzy_system():
    """TC-06: Hybrid Neuro-Fuzzy ANN training and fuzzy parameter tuning."""
    neuro_fuzzy = HybridNeuroFuzzy()

    # Synthetic training features: [returns, spread, volume, vol, momentum]
    np.random.seed(42)
    X = np.random.randn(30, 5)
    y = np.random.randn(30, 2)

    loss_history = neuro_fuzzy.train(X, y, epochs=15)
    assert len(loss_history) == 15
    assert loss_history[-1] <= loss_history[0], "Neural network training must achieve loss reduction"

    features = np.array([0.01, 0.02, 1000.0, 0.018, 0.05])
    alloc = neuro_fuzzy.compute_neuro_fuzzy_allocation(
        rsi=30.0,
        macd_hist=0.8,
        volatility=0.015,
        features=features
    )
    assert 0.0 <= alloc <= 1.0


# ---------------------------------------------------------------------------
# TC-07: Supervised Perceptron
# ---------------------------------------------------------------------------

def test_tc07_perceptron_liquidity():
    """TC-07: Supervised Perceptron classification of market liquidity."""
    perceptron = LiquidityPerceptron(learning_rate=0.1, max_epochs=50)

    # Synthetic data: High liquidity has tight spread & high volume
    # Low liquidity has wide spread & low volume
    X = np.array([
        [0.01, 5000.0],  # High
        [0.02, 4500.0],  # High
        [0.015, 6000.0], # High
        [0.25, 200.0],   # Low
        [0.30, 150.0],   # Low
        [0.40, 100.0],   # Low
    ])
    # Normalize features for numeric stability
    X_norm = np.copy(X)
    X_norm[:, 0] = X[:, 0] / 0.5
    X_norm[:, 1] = X[:, 1] / 6000.0
    y = np.array([1, 1, 1, 0, 0, 0])

    train_res = perceptron.fit(X_norm, y)
    assert train_res["final_errors"] == 0, "Perceptron should linearly separate distinct liquidity clusters"

    preds = perceptron.predict(X_norm)
    assert np.array_equal(preds, y)

    res_single = perceptron.classify_liquidity(spread=0.01, volume=5000.0)
    assert res_single["label"] in ["High Liquidity", "Low Liquidity"]


# ---------------------------------------------------------------------------
# TC-08: Unsupervised KMeans Clustering
# ---------------------------------------------------------------------------

def test_tc08_regime_clustering():
    """TC-08: Unsupervised market regime discovery into 3 clusters."""
    clustering = MarketRegimeClustering(n_clusters=3, random_state=42)

    # 3 distinct clusters: Low vol, Normal, High vol
    c0 = np.random.normal(loc=[0.001, 0.005], scale=0.001, size=(20, 2))  # Low
    c1 = np.random.normal(loc=[0.002, 0.025], scale=0.002, size=(20, 2))  # Normal
    c2 = np.random.normal(loc=[-0.005, 0.065], scale=0.005, size=(20, 2)) # High
    data = np.vstack([c0, c1, c2])

    clustering.fit(data)
    assert clustering.fitted is True

    # Test predictions
    regime_low = clustering.predict_regime(np.array([0.001, 0.005]))
    regime_high = clustering.predict_regime(np.array([-0.005, 0.065]))

    assert regime_low["regime"] in [0, 1, 2]
    assert regime_high["regime"] in [0, 1, 2]
    assert regime_low["label"] == "Low Volatility"
    assert regime_high["label"] == "High Volatility"


# ---------------------------------------------------------------------------
# TC-09 & TC-10: FinBERT Sentiment & Staleness Expiry
# ---------------------------------------------------------------------------

def test_tc09_finbert_sentiment():
    """TC-09: Financial sentiment analysis produces normalized [-1, 1] polarity."""
    analyzer = FinBERTSentimentAnalyzer(use_offline_simulation=True)

    bullish_headline = "Company profits surge to record high beating analyst expectations"
    res_pos = analyzer.analyze_headline(bullish_headline)
    assert res_pos["score"] > 0.0
    assert res_pos["label"] == "positive"

    bearish_headline = "Company misses earnings with severe drop in revenue and debt warning"
    res_neg = analyzer.analyze_headline(bearish_headline)
    assert res_neg["score"] < 0.0
    assert res_neg["label"] == "negative"

    neutral_headline = "Federal Reserve announces regular scheduled board meeting date"
    res_neu = analyzer.analyze_headline(neutral_headline)
    assert res_neu["score"] == 0.0
    assert res_neu["label"] == "neutral"


def test_tc10_sentiment_staleness():
    """TC-10: Sentiment caching TTL and staleness fallback."""
    analyzer = FinBERTSentimentAnalyzer(use_offline_simulation=True)
    test_key = "omniquant:sentiment:test_ttl"

    # Cache with very short TTL = 1 second
    analyzer.cache_sentiment_in_redis(score=0.82, ttl=1, key=test_key)

    # Immediately check: should be valid
    valid_res = analyzer.get_cached_sentiment(key=test_key)
    assert valid_res["is_stale"] is False
    assert valid_res["status"] == "VALID"
    assert valid_res["score"] == 0.82

    # Wait for expiry
    time.sleep(1.2)

    stale_res = analyzer.get_cached_sentiment(key=test_key)
    assert stale_res["is_stale"] is True
    assert stale_res["status"] == "SENTIMENT_STALE"
    assert stale_res["score"] == 0.0
