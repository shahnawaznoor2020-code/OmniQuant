"""Experiment 10: Local Financial Sentiment Analysis using FinBERT.
Analyzes financial headlines using ProsusDE/finbert or a high-fidelity deterministic simulation fallback.
Converts polarity into:
  -1.0 -> strongly negative
   0.0 -> neutral
  +1.0 -> strongly positive
Stores latest sentiment in Redis key: `omniquant:sentiment:score` with TTL = 300 seconds.
Includes memory fallback when Redis is offline and logs SENTIMENT_STALE when expired.
"""

import time
import logging
import math
from typing import Dict, Any, Optional
from src.config import settings

logger = logging.getLogger("omniquant.finbert_nlp")

# In-memory Redis simulation cache for offline environments
_IN_MEMORY_CACHE: Dict[str, Dict[str, Any]] = {}

# Try importing redis
try:
    import redis
    _REDIS_CLIENT = redis.Redis(
        host=settings.REDIS_HOST,
        port=settings.REDIS_PORT,
        db=settings.REDIS_DB,
        socket_timeout=1.0,
        decode_responses=True
    )
    # Check if redis server is responsive
    _REDIS_CLIENT.ping()
    HAS_REDIS = True
except Exception:
    HAS_REDIS = False
    _REDIS_CLIENT = None

# Try importing transformers / torch for FinBERT
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class FinBERTSentimentAnalyzer:
    """FinBERT Financial Sentiment Engine with offline caching and staleness protection."""

    def __init__(self, use_offline_simulation: bool = False):
        self.use_offline = use_offline_simulation or not HAS_TRANSFORMERS
        self.model = None
        self.tokenizer = None
        self.model_name = "ProsusDE/finbert"

        # Lexicon for deterministic simulation fallback
        self._positive_words = {
            "surge", "surges", "jump", "jumps", "beat", "beats", "profit", "gain",
            "gains", "growth", "record", "bull", "bullish", "rally", "dividend", "upbeat"
        }
        self._negative_words = {
            "drop", "drops", "plunge", "plunges", "miss", "misses", "loss", "losses",
            "fall", "falls", "bear", "bearish", "crash", "downgrade", "debt", "warning", "risk"
        }

        if not self.use_offline:
            try:
                logger.info("Attempting to load FinBERT model: %s", self.model_name)
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
                self.model.eval()
                logger.info("FinBERT successfully loaded.")
            except Exception as exc:
                logger.warning("Could not load HuggingFace FinBERT (%s). Falling back to deterministic NLP simulator.", exc)
                self.use_offline = True

    def _deterministic_sentiment(self, headline: str) -> Dict[str, Any]:
        """High-fidelity deterministic rule-based sentiment fallback when offline."""
        headline_lower = headline.lower()
        words = set(headline_lower.replace(",", "").replace(".", "").split())

        pos_count = sum(1 for w in words if w in self._positive_words)
        neg_count = sum(1 for w in words if w in self._negative_words)

        if pos_count > neg_count:
            score = round(min(0.3 + 0.35 * pos_count, 1.0), 4)
            label = "positive"
        elif neg_count > pos_count:
            score = round(max(-0.3 - 0.35 * neg_count, -1.0), 4)
            label = "negative"
        else:
            score = 0.0
            label = "neutral"

        return {
            "score": score,
            "label": label,
            "headline": headline,
            "provider": "deterministic_simulation"
        }

    def analyze_headline(self, headline: str) -> Dict[str, Any]:
        """Analyzes sentiment for a financial headline and returns normalized score in [-1.0, 1.0]."""
        if not isinstance(headline, str):
            raise TypeError("headline must be a string")
        if not headline.strip():
            return {"score": 0.0, "label": "neutral", "headline": headline,
                    "provider": "deterministic_simulation"}
        if self.use_offline or self.model is None or self.tokenizer is None:
            return self._deterministic_sentiment(headline)

        try:
            inputs = self.tokenizer(headline, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0].tolist()

            # FinBERT class mapping: 0 -> positive, 1 -> negative, 2 -> neutral
            pos_prob, neg_prob, neu_prob = probs[0], probs[1], probs[2]
            score = round(pos_prob - neg_prob, 4)

            if score > 0.15:
                label = "positive"
            elif score < -0.15:
                label = "negative"
            else:
                label = "neutral"

            return {
                "score": score,
                "label": label,
                "headline": headline,
                "provider": "ProsusDE/finbert",
                "probabilities": {"positive": pos_prob, "negative": neg_prob, "neutral": neu_prob}
            }
        except Exception as exc:
            logger.warning("FinBERT inference failed: %s. Using deterministic fallback.", exc)
            return self._deterministic_sentiment(headline)

    def cache_sentiment_in_redis(
        self,
        score: float,
        ttl: int = settings.SENTIMENT_TTL,
        key: str = "omniquant:sentiment:score"
    ) -> None:
        """Stores sentiment in Redis with TTL. Uses in-memory fallback if Redis is offline."""
        if not math.isfinite(float(score)) or not -1.0 <= float(score) <= 1.0:
            raise ValueError("sentiment score must be finite and in [-1, 1]")
        if ttl < 1:
            raise ValueError("sentiment TTL must be at least one second")
        now = time.time()
        if HAS_REDIS and _REDIS_CLIENT:
            try:
                _REDIS_CLIENT.set(key, str(score), ex=ttl)
                return
            except Exception as exc:
                logger.warning("Redis set failed: %s. Reverting to in-memory cache.", exc)

        # In-memory storage with explicit expiry timestamp
        _IN_MEMORY_CACHE[key] = {
            "value": score,
            "expires_at": now + ttl
        }

    def get_cached_sentiment(
        self,
        key: str = "omniquant:sentiment:score"
    ) -> Dict[str, Any]:
        """Retrieves cached sentiment. Flags SENTIMENT_STALE if expired."""
        now = time.time()

        if HAS_REDIS and _REDIS_CLIENT:
            try:
                val = _REDIS_CLIENT.get(key)
                if val is not None:
                    return {
                        "score": float(val),
                        "is_stale": False,
                        "status": "VALID"
                    }
                else:
                    logger.warning("SENTIMENT_STALE: Redis key '%s' expired or not found.", key)
                    return {
                        "score": 0.0,
                        "is_stale": True,
                        "status": "SENTIMENT_STALE"
                    }
            except Exception as exc:
                logger.warning("Redis get error: %s. Checking in-memory cache.", exc)

        # In-memory cache check
        cached = _IN_MEMORY_CACHE.get(key)
        if cached:
            if now < cached["expires_at"]:
                return {
                    "score": float(cached["value"]),
                    "is_stale": False,
                    "status": "VALID"
                }
            else:
                logger.warning("SENTIMENT_STALE: In-memory sentiment key '%s' expired.", key)
                return {
                    "score": 0.0,
                    "is_stale": True,
                    "status": "SENTIMENT_STALE"
                }

        logger.warning("SENTIMENT_STALE: No sentiment record found for key '%s'.", key)
        return {
            "score": 0.0,
            "is_stale": True,
            "status": "SENTIMENT_STALE"
        }
