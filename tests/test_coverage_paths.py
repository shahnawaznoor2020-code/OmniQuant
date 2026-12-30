"""Focused edge-case tests for branches not exercised by the public examples."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from src.ai_models import dual_neural_net as dn
from src.ai_models import logic_engine as le
from src.ai_models import neuro_fuzzy as nf
from src import config
from src.execution.dark_pool import DarkPoolMinimaxEngine
from src.infrastructure import graph_router as gr
from src.infrastructure.chassis_optimizer import optimize_chassis_layout


def test_config_readers_and_settings_validation(monkeypatch):
    monkeypatch.setenv("BAD_INT", "nope")
    monkeypatch.setenv("LOW_INT", "0")
    monkeypatch.setenv("BAD_FRAC", "nan")
    monkeypatch.setenv("ONE_FRAC", "1")
    assert config._read_int("BAD_INT", 7) == 7
    assert config._read_int("LOW_INT", 7, 1) == 7
    assert config._read_fraction("BAD_FRAC", .25) == .25
    assert config._read_fraction("ONE_FRAC", .3, allow_one=False) == .3
    s = config.Settings(TRADING_MODE="live", MAX_POSITION_PERCENT=.8,
                        MIN_CASH_PERCENT=.3, LOG_LEVEL="BOGUS")
    assert (s.TRADING_MODE, s.MAX_POSITION_PERCENT, s.MIN_CASH_PERCENT, s.LOG_LEVEL) == ("paper", .25, .1, "INFO")


def test_logic_numeric_and_order_branches():
    engine = le.DeclarativeRuleEngine()
    assert not engine.validate_trade({"quantity": "x"})["approved"]
    base = dict(quantity=1, price=10, portfolio_equity=1000, portfolio_cash=900,
                current_position_value=0, side="BUY")
    for field, value in (("quantity", float("nan")), ("price", 0), ("portfolio_equity", -1),
                         ("portfolio_cash", -1), ("current_position_value", -1), ("side", "wat")):
        order = base | {field: value}
        assert not engine.validate_trade(order)["approved"]
    assert not engine.validate_trade(base | {"side": "SELL", "current_position_value": 1})["approved"]
    assert engine.validate_trade(base | {"side": "SELL", "current_position_value": 10})["approved"]
    assert not le.validate_trade(base | {"quantity": "bad"})["approved"]


def test_perceptron_and_regime_validation_fallbacks():
    p = dn.LiquidityPerceptron()
    for x, y in ((np.array([1, 2]), [1]), (np.ones((2, 3)), [0, 1]), (np.ones((2, 2)), [0]),
                 (np.array([[np.nan, 1]]), [1])):
        with pytest.raises(ValueError): p.fit(x, y)
    p.fit([[0, 1], [1, 0]], [1, 0])
    dn.LiquidityPerceptron(max_epochs=2).fit([[0, 0]], [1])
    assert p.predict([0, 1]).shape == (1,)
    dn.LiquidityPerceptron(max_epochs=1).fit([[1, 0]], [1])
    for x in ([1], [[1, 2, 3]], [[np.inf, 1]]):
        with pytest.raises(ValueError): p.predict(x)
    with pytest.raises(ValueError): dn.MarketRegimeClustering(1)
    m = dn.MarketRegimeClustering(2)
    for x in ([1], [[1, 2, 3]], [[np.nan], [1], [2]]):
        with pytest.raises(ValueError): m.fit(x)
    m.fit([[0], [1]])
    with pytest.raises(ValueError): m.predict_regime([1, 2])
    with pytest.raises(ValueError): m.predict_regime([[1], [2]])
    with pytest.raises(ValueError): m.predict_regime([np.inf])
    assert m.predict_regime([.5])["confidence"] == .95
    fallback = dn.MarketRegimeClustering()
    assert [fallback.predict_regime([.01, v])["regime"] for v in (.01, .025, .05)] == [0, 1, 2]
    single = dn.MarketRegimeClustering(2)
    single.fit([[0], [1]])
    assert single.predict_regime([0])["confidence"] == .95


def test_dark_pool_validation_and_small_schedules():
    for args in ((0, .1), (1, -1), (1, math.inf)):
        with pytest.raises(ValueError): DarkPoolMinimaxEngine(*args)
    engine = DarkPoolMinimaxEngine(4)
    with pytest.raises(TypeError): engine._generate_candidate_partitions(2.5)
    assert engine.schedule_block_execution(0)["strategy"] == "EMPTY"
    assert engine._generate_candidate_partitions(0) == [[0]]
    assert engine.schedule_block_execution(2)["slice_schedule"] == [2]
    with pytest.raises(ValueError): engine.schedule_block_execution(10, -1)
    with pytest.raises(ValueError): engine.schedule_block_execution(10, math.inf)


def test_graph_and_optimizer_edges():
    assert not gr.find_path_bfs({}, "a", "b")["found"]
    assert gr.find_path_dfs({"a": {}}, "a", "a")["path"] == ["a"]
    assert gr.find_path_bfs({"a": {}}, "a", "a")["path"] == ["a"]
    assert not gr.find_path_dfs({"a": {"b": 1}, "b": {"a": 1}, "c": {}}, "a", "c")["found"]
    assert not gr.find_path_dfs({"a": {}}, "a", "unknown")["found"]
    assert gr._calculate_total_latency({}, ["a"]) == 0
    with pytest.raises(ValueError): optimize_chassis_layout([])
    blades = [{"traffic_weight": 1} for _ in range(9)]
    blades[0] = {"traffic_weight": -1}
    with pytest.raises(ValueError): optimize_chassis_layout(blades)


def test_indicator_and_fuzzy_boundaries(monkeypatch):
    for function, args in ((nf.calculate_rsi, ([1, 2], 0)),
                           (nf.calculate_macd, ([1, 2], 5, 4, 1)),
                           (nf.calculate_rolling_volatility, ([1, 2], 1))):
        with pytest.raises(ValueError): function(*args)
    assert nf.calculate_rsi([1, 2, 3], 14) == 50
    assert nf.calculate_rsi([1, 2, 3], 2) == 100
    assert nf.calculate_macd(np.arange(1, 50), 2, 4, 2)[0] != 0
    assert nf.calculate_rolling_volatility(np.arange(1, 30), 3) > 0
    assert nf.calculate_rolling_volatility([1, 2], 20) == .015
    assert nf._triangular_membership(0, 1, 2, 3) == 0
    assert nf._triangular_membership(2, 1, 2, 3) == 1
    assert nf._triangular_membership(2.5, 1, 2, 3) == .5
    ctl = nf.ContinuousFuzzyController()
    with pytest.raises(ValueError): ctl.compute_allocation(50, 0, -1)
    ctl.rsi_params = {k: (10000, 1) for k in ctl.rsi_params}
    assert 0 <= ctl.compute_allocation(50, 0, .01) <= 1
    fis = nf.MultiAssetFIS()
    with pytest.raises(ValueError): fis.allocate_portfolio({}, 2)
    with pytest.raises(ValueError): fis.allocate_portfolio({"X": {"rsi": math.nan}})
    monkeypatch.setattr(fis.single_fis, "compute_allocation", lambda *a: 0.0)
    assert fis.allocate_portfolio({"X": {}}) == {"X": 0.0}


def test_hybrid_numpy_fallback_paths():
    hybrid = nf.HybridNeuroFuzzy()
    with pytest.raises(ValueError): hybrid.train([[1]], [[1, 2]])
    with pytest.raises(ValueError): hybrid.train(np.ones((2, 5)), np.ones((2, 3)))
    with pytest.raises(ValueError): hybrid.train(np.full((1, 5), np.nan), np.zeros((1, 2)))
    if not nf.HAS_TORCH:
        features, targets = np.arange(20, dtype=float).reshape(4, 5), np.ones((4, 2))
        losses = hybrid.train(features, targets, 2)
        assert len(losses) == 2
        assert len(hybrid.predict_adjustments(features[0])) == 2
    with pytest.raises(ValueError): hybrid.predict_adjustments([1, 2])
    assert len(nf.HybridNeuroFuzzy().predict_adjustments(np.ones(5))) == 2
    hybrid.update_fuzzy_parameters(100, -10)
    assert hybrid.fuzzy_controller.vol_scale == .25
    assert 0 <= hybrid.compute_neuro_fuzzy_allocation(50, 0, .02, np.ones(5)) <= 1


def test_database_migration_exception(monkeypatch):
    from src import database
    class BrokenConnection:
        def __enter__(self): return self
        def __exit__(self, *_args): return False
        def cursor(self): raise RuntimeError("simulated migration failure")
        def close(self): pass
    monkeypatch.setattr(database, "get_connection", lambda *_args: BrokenConnection())
    with pytest.raises(RuntimeError, match="simulated"):
        database.initialize_database()


def test_database_legacy_migration(tmp_path):
    import sqlite3
    from src.database import initialize_database
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE system_telemetry (id INTEGER PRIMARY KEY, timestamp TEXT, equity REAL, cash REAL)")
    initialize_database(str(path))
    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(system_telemetry)")}
    assert "kill_switch_active" in columns and "rsi" in columns


def test_engine_tick_demo_and_killswitch(tmp_path):
    import asyncio
    import sys
    from types import SimpleNamespace
    from src.engine.main_loop import OmniQuantMasterEngine
    class ConnectedRedis:
        def __init__(self): self.value = "0"
        def ping(self): return True
        def get(self, *_a): return self.value
        def set(self, _key, value): self.value = value
    client = ConnectedRedis()
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setitem(sys.modules, "redis", SimpleNamespace(Redis=lambda **_kw: client))
    engine = OmniQuantMasterEngine(str(tmp_path / "engine.sqlite"), use_simulation=True)
    monkeypatch.undo()
    engine.neuro_fuzzy.compute_neuro_fuzzy_allocation = lambda **_kwargs: .25
    engine.multi_fis.allocate_portfolio = lambda *_args, **_kwargs: {"AAPL": .25, "MSFT": .25, "NVDA": .25}
    tick = asyncio.run(engine.process_market_tick("AAPL", 181.0, 10000, .01, "profits surge"))
    assert tick["symbol"] == "AAPL"
    assert tick["execution"] is not None
    engine.trigger_killswitch(True)
    engine._refresh_killswitch()
    with pytest.raises(ValueError): asyncio.run(engine.process_market_tick("AAPL", 0, 1, .01))
    engine.trigger_killswitch(False)
    class BrokenRedis:
        def set(self, *_a): raise RuntimeError("redis set unavailable")
        def get(self, *_a): raise RuntimeError("redis get unavailable")
    engine.redis_client = BrokenRedis()
    engine.trigger_killswitch(False)
    engine._refresh_killswitch()
    class BrokenBroker:
        def cancel_orders(self): raise RuntimeError("cancel unavailable")
        def close_all_positions(self, **_kw): pass
    engine.agent.alpaca_client = BrokenBroker()
    engine.trigger_killswitch(True)
    engine.agent.alpaca_client = None
    engine.trigger_killswitch(False)
    class WorkingBroker:
        def cancel_orders(self): pass
        def close_all_positions(self, **_kw): pass
    engine.agent.alpaca_client = WorkingBroker()
    engine.trigger_killswitch(True)
    engine.agent.alpaca_client = None
    engine.trigger_killswitch(False)
    engine.redis_client = None
    engine.bfs_route = {"found": False, "path": [], "latency_ms": 0}
    from src.ai_models.finbert_nlp import _IN_MEMORY_CACHE
    _IN_MEMORY_CACHE.clear()
    # A valid but untracked symbol exercises dynamic history and route rejection.
    tick = asyncio.run(engine.process_market_tick("XYZ", 50.0, 1000, .01))
    assert tick["symbol"] == "XYZ"
    engine.bfs_route = {"found": True, "path": ["CLIENT_GW", "EXCHANGE_CORE"], "latency_ms": .1}
    engine.dfs_route = {"found": True, "path": ["CLIENT_GW", "CLEARING_HOUSE"], "latency_ms": .1}
    original_execute = engine.agent.execute_order
    calls = {"n": 0}
    def reject_second(order):
        calls["n"] += 1
        if calls["n"] == 2:
            return {"status": "REJECTED_RISK", "quantity": order["quantity"]}
        return original_execute(order)
    engine.agent.execute_order = reject_second
    engine.dark_pool.schedule_block_execution = lambda **_kw: {"slice_schedule": [0, 1, 1], "expected_penalty": 0.1}
    asyncio.run(engine.process_market_tick("AAPL", 182.0, 10000, .01, "profit beats"))
    async def demo_tick(**_kwargs):
        return {"regime": "Normal", "liquidity": "High", "rsi": 50, "macd_hist": 0.1,
                "fuzzy_allocation": .2, "multi_asset_allocation": .2, "sentiment_score": .1,
                "approved": True, "execution": {"shares": 1, "slices": [1], "bfs_route": ["a", "b"],
                "bfs_latency": .1, "dfs_latency": .2}, "portfolio": {"equity": 100000, "cash": 90000}}
    engine.process_market_tick = demo_tick
    asyncio.run(engine.run_demo_simulation(steps=1))


def test_engine_cli_entrypoint(monkeypatch):
    import runpy
    import sys
    from src import database
    monkeypatch.setattr(database, "initialize_database", lambda *_a: None)
    path = Path(__file__).resolve().parents[1] / "src" / "engine" / "main_loop.py"
    import types, asyncio
    for idx, argv in enumerate(([str(path), "--demo", "--steps", "0"], [str(path), "--steps", "0"])):
        monkeypatch.setattr(sys, "argv", argv)
        if idx == 0:
            monkeypatch.setitem(sys.modules, "uvloop", None)
        else:
            monkeypatch.setitem(sys.modules, "uvloop", types.SimpleNamespace(EventLoopPolicy=object))
            monkeypatch.setattr(asyncio, "set_event_loop_policy", lambda _policy: None)
        runpy.run_path(str(path), run_name="__main__")


def test_finbert_cache_paths(monkeypatch):
    from src.ai_models import finbert_nlp as fin
    analyzer = fin.FinBERTSentimentAnalyzer(use_offline_simulation=True)
    for score in (math.nan, 2):
        with pytest.raises(ValueError): analyzer.cache_sentiment_in_redis(score)
    with pytest.raises(ValueError): analyzer.cache_sentiment_in_redis(.1, ttl=0)
    class Redis:
        def __init__(self, fail=False, value=None): self.fail, self.value = fail, value
        def set(self, *a, **k):
            if self.fail: raise RuntimeError()
            self.value = a[1]
        def get(self, *a):
            if self.fail: raise RuntimeError()
            return self.value
    monkeypatch.setattr(fin, "HAS_REDIS", True)
    monkeypatch.setattr(fin, "_REDIS_CLIENT", Redis(value="0.4"))
    analyzer.cache_sentiment_in_redis(.2, key="redis")
    assert analyzer.get_cached_sentiment("redis")["score"] == .2
    monkeypatch.setattr(fin, "_REDIS_CLIENT", Redis(value=None))
    assert analyzer.get_cached_sentiment("missing")["is_stale"]
    monkeypatch.setattr(fin, "_REDIS_CLIENT", Redis(fail=True))
    analyzer.cache_sentiment_in_redis(.3, key="fallback")
    assert analyzer.get_cached_sentiment("fallback")["score"] == .3


def test_finbert_model_inference_with_fakes(monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from src.ai_models import finbert_nlp as fin

    class FakeModel:
        def eval(self): return self
        def __call__(self, **_kwargs): return SimpleNamespace(logits="fake")
    class FakeLoader:
        @staticmethod
        def from_pretrained(_name): return FakeModel()
    class Probabilities:
        values = [.8, .1, .1]
        def __getitem__(self, _index): return self
        def tolist(self): return self.values
    fake_torch = SimpleNamespace(
        no_grad=lambda: nullcontext(),
        nn=SimpleNamespace(functional=SimpleNamespace(softmax=lambda *_a, **_k: Probabilities()))
    )
    monkeypatch.setattr(fin, "HAS_TRANSFORMERS", True)
    monkeypatch.setattr(fin, "AutoTokenizer", FakeLoader, raising=False)
    monkeypatch.setattr(fin, "AutoModelForSequenceClassification", FakeLoader, raising=False)
    monkeypatch.setattr(fin, "torch", fake_torch, raising=False)
    analyzer = fin.FinBERTSentimentAnalyzer()
    analyzer.tokenizer = lambda *_a, **_k: {"input_ids": "fake"}
    result = analyzer.analyze_headline("market")
    assert result["label"] == "positive" and result["score"] == .7
    Probabilities.values = [.1, .8, .1]
    assert analyzer.analyze_headline("drop")["label"] == "negative"
    Probabilities.values = [.3, .2, .5]
    assert analyzer.analyze_headline("flat")["label"] == "neutral"
    analyzer.model = SimpleNamespace(__call__=lambda **_k: None)
    class Failing:
        def __call__(self, **_kwargs): raise RuntimeError("inference failure")
    analyzer.model = Failing()
    assert analyzer.analyze_headline("profit surges")["provider"] == "deterministic_simulation"
    monkeypatch.setattr(fin, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *_a: (_ for _ in ()).throw(RuntimeError("load"))), raising=False)
    assert fin.FinBERTSentimentAnalyzer().use_offline
    import importlib, sys, types
    class RedisClient:
        def __init__(self, **_kw): pass
        def ping(self): return True
    redis = types.ModuleType("redis")
    redis.Redis = RedisClient
    monkeypatch.setitem(sys.modules, "redis", redis)
    spec = importlib.util.spec_from_file_location("src.ai_models.finbert_fake_redis", fin.__file__)
    fresh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, fresh)
    spec.loader.exec_module(fresh)
    assert fresh.HAS_REDIS
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = transformers.AutoModelForSequenceClassification = object
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    spec2 = importlib.util.spec_from_file_location("src.ai_models.finbert_fake_torch_import", fin.__file__)
    fresh2 = importlib.util.module_from_spec(spec2)
    monkeypatch.setitem(sys.modules, spec2.name, fresh2)
    spec2.loader.exec_module(fresh2)
    assert fresh2.HAS_TRANSFORMERS


def test_dashboard_cache_and_price_paths(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    from src.ui import dashboard as ui
    from src.database import initialize_database, record_trade_execution, record_telemetry, record_sentiment_history
    path = str(tmp_path / "dashboard.sqlite")
    initialize_database(path)
    monkeypatch.setitem(sys.modules, "redis", SimpleNamespace(Redis=lambda **_k: (_ for _ in ()).throw(ConnectionError())))
    assert ui._killswitch_state(path) is False
    ui._set_killswitch(True, path)
    assert ui._killswitch_state(path) is True
    ui._set_killswitch(False, path)
    class RedisWriteFail:
        def get(self, *_a): return "1"
        def set(self, *_a): raise RuntimeError("write unavailable")
    monkeypatch.setitem(sys.modules, "redis", SimpleNamespace(Redis=lambda **_kw: RedisWriteFail()))
    assert ui._killswitch_state(path) is True
    ui._set_killswitch(True, path)
    record_trade_execution("AAPL", "BUY", 2, 10, "LIMIT", "test", timestamp="2025-01-01T00:00:00Z", db_path=path)
    record_trade_execution("AAPL", "SELL", 1, 11, "LIMIT", "test", timestamp="2025-01-01T00:01:00Z", db_path=path)
    record_trade_execution("AAPL", "BUY", 1, 12, "LIMIT", "test", timestamp="bad", db_path=path)
    assert len(ui._price_figure([], "AAPL").data) == 1
    assert len(ui._price_figure([{"symbol":"AAPL","side":"BUY","price":10,"timestamp":"bad"}], "AAPL").data) == 0
    assert len(ui._price_figure([
        {"symbol":"AAPL","side":"BUY","price":10,"timestamp":"2025-01-01T00:00:00Z"},
        {"symbol":"AAPL","side":"SELL","price":11,"timestamp":"2025-01-01T00:01:00Z"}], "AAPL").data) == 3


def test_historical_market_bar_storage_and_chart(tmp_path):
    from src.database import initialize_database, record_market_bar, fetch_recent_market_bars
    from src.ui.dashboard import _price_figure
    path = str(tmp_path / "market.sqlite")
    initialize_database(path)
    record_market_bar("AAPL", "2026-09-09T20:00:00+00:00", 10, 12, 9, 11, 100, path)
    record_market_bar("AAPL", "2026-09-10T20:00:00+00:00", 11, 13, 10, 12, 120, path)
    # Upsert leaves one bar per symbol/session.
    record_market_bar("AAPL", "2026-09-10T20:00:00+00:00", 11, 14, 10, 13, 150, path)
    bars = fetch_recent_market_bars("AAPL", db_path=path)
    assert len(bars) == 2 and bars[-1]["close"] == 13
    fig = _price_figure([], "AAPL", bars)
    assert len(fig.data) == 1 and list(fig.data[0].close) == [11, 13]
    trades = [
        {"symbol": "AAPL", "side": "BUY", "price": 11, "timestamp": "2026-09-09T20:00:00+00:00"},
        {"symbol": "AAPL", "side": "SELL", "price": 12, "timestamp": "2026-09-10T20:00:00+00:00"},
    ]
    with_markers = _price_figure(trades, "AAPL", bars)
    assert len(with_markers.data) == 3


def test_dashboard_populated_render(monkeypatch, tmp_path):
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from streamlit.testing.v1 import AppTest
    from src.database import initialize_database, record_trade_execution, record_telemetry, record_sentiment_history
    path = str(tmp_path / "populated.sqlite")
    initialize_database(path)
    ts = "2026-01-01T12:00:00+00:00"
    record_trade_execution("AAPL", "BUY", 3, 100, "LIMIT", "test", timestamp=ts, db_path=path)
    record_telemetry(100100, 99700, timestamp=ts, db_path=path)
    record_sentiment_history("outlook", .4, "positive", timestamp=ts, db_path=path)
    monkeypatch.setenv("SQLITE_DATABASE", path)
    class Redis:
        def get(self, *_a): return "0"
        def set(self, *_a): pass
    monkeypatch.setitem(sys.modules, "redis", SimpleNamespace(Redis=lambda **_kw: Redis()))
    dashboard_path = Path(__file__).resolve().parents[1] / "src" / "ui" / "dashboard.py"
    app = AppTest.from_file(str(dashboard_path), default_timeout=20).run()
    assert not app.exception
    assert app.dataframe


def test_optional_torch_model_path_with_fake_backend(monkeypatch):
    """Exercise the torch-specific architecture and train/inference branches offline."""
    import importlib
    import sys
    import types

    class FakeTensor:
        def __init__(self, value=None): self.value = np.asarray(value if value is not None else [0., 0.])
        def unsqueeze(self, _dim): return self
        def squeeze(self, _dim=None): return self
        def numpy(self): return np.array([.1, 1.2], dtype=np.float32)
    class Module:
        def __init__(self): pass
        def parameters(self): return []
        def train(self): pass
        def eval(self): pass
        def __call__(self, _x): return FakeTensor()
    class Sequential(Module):
        def __init__(self, *_layers): super().__init__()
    class Linear:
        def __init__(self, *_a): pass
    class Loss:
        def backward(self): pass
        def item(self): return .25
    nn = types.ModuleType("torch.nn")
    nn.Module, nn.Sequential, nn.Linear, nn.ReLU = Module, Sequential, Linear, lambda: object()
    nn.MSELoss = lambda: (lambda *_a: Loss())
    optim = types.ModuleType("torch.optim")
    class Adam:
        def __init__(self, *_a, **_k): pass
        def zero_grad(self): pass
        def step(self): pass
    optim.Adam = Adam
    torch = types.ModuleType("torch")
    torch.__path__ = []
    torch.Tensor = FakeTensor
    torch.float32 = object()
    torch.tensor = lambda value, **_kwargs: FakeTensor(value)
    from contextlib import nullcontext
    torch.no_grad = nullcontext
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", nn)
    monkeypatch.setitem(sys.modules, "torch.optim", optim)
    path = Path(nf.__file__)
    spec = importlib.util.spec_from_file_location("src.ai_models.neuro_fuzzy_fake_torch", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert module.HAS_TORCH
    hybrid = module.HybridNeuroFuzzy()
    assert hybrid.train(np.ones((2, 5)), np.ones((2, 2)), epochs=2) == [.25, .25]
    assert hybrid.predict_adjustments(np.ones(5)) == pytest.approx((.1, 1.2))
    assert hybrid.compute_neuro_fuzzy_allocation(50, 0, .02, np.ones(5)) >= 0
    assert module.RegimeAdjustmentANN().forward(FakeTensor()).numpy().shape == (2,)


def test_indicator_shape_errors_and_finbert_empty_stale(monkeypatch):
    from src.ai_models import finbert_nlp as fin
    analyzer = fin.FinBERTSentimentAnalyzer(use_offline_simulation=True)
    with pytest.raises(TypeError): analyzer.analyze_headline(None)
    assert analyzer.analyze_headline("  ")["label"] == "neutral"
    monkeypatch.setattr(fin, "HAS_REDIS", False)
    assert analyzer.get_cached_sentiment("absent")["status"] == "SENTIMENT_STALE"
    for func in (nf.calculate_rsi, nf.calculate_macd, nf.calculate_rolling_volatility):
        for values_arg in ([[[1, 2], [3, 4]], [1, 0, 2]]):
            with pytest.raises(ValueError): func(values_arg)


def test_alpaca_optional_broker_paths(monkeypatch):
    import importlib
    import sys
    import types
    from src.execution import alpaca_client as alp
    trading = types.ModuleType("alpaca.trading")
    client_module = types.ModuleType("alpaca.trading.client")
    requests_module = types.ModuleType("alpaca.trading.requests")
    enums_module = types.ModuleType("alpaca.trading.enums")
    class Broker:
        def __init__(self, **_kw): pass
        def submit_order(self, **_kw): return types.SimpleNamespace(id="order-1")
        def cancel_orders(self): pass
        def close_all_positions(self, **_kw): pass
    class Request:
        def __init__(self, **kwargs): self.kwargs = kwargs
    class Enum:
        BUY, SELL, DAY, GTC = "buy", "sell", "day", "gtc"
    client_module.TradingClient = Broker
    requests_module.MarketOrderRequest = requests_module.LimitOrderRequest = Request
    enums_module.OrderSide = enums_module.TimeInForce = Enum
    alpaca = types.ModuleType("alpaca")
    alpaca.__path__ = []
    trading.__path__ = []
    monkeypatch.setitem(sys.modules, "alpaca", alpaca)
    monkeypatch.setitem(sys.modules, "alpaca.trading", trading)
    monkeypatch.setitem(sys.modules, "alpaca.trading.client", client_module)
    monkeypatch.setitem(sys.modules, "alpaca.trading.requests", requests_module)
    monkeypatch.setitem(sys.modules, "alpaca.trading.enums", enums_module)
    spec = importlib.util.spec_from_file_location("src.execution.alpaca_fake", alp.__file__)
    fresh = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, fresh)
    spec.loader.exec_module(fresh)
    assert fresh.HAS_ALPACA
    default_agent = fresh.TradingAgent()
    assert default_agent.use_simulation
    default_agent.cash = default_agent.initial_equity + 1
    assert default_agent.update_portfolio_state({})["peak_equity"] == default_agent.initial_equity + 1
    agent = fresh.TradingAgent(1000, use_simulation=False)
    buy = agent.generate_order("X", "BUY", 1, 10, "MARKET")
    assert agent.execute_order(buy)["status"] == "SUBMITTED_PAPER"
    assert agent.execute_order(agent.generate_order("X", "BUY", 1, 10))["broker_order_id"] == "order-1"
    class FailingBroker(Broker):
        def submit_order(self, **_kw): raise RuntimeError("broker offline")
    agent.alpaca_client = FailingBroker()
    assert agent.execute_order(agent.generate_order("X", "BUY", 1, 10))["status"] == "FILLED_SIMULATED"
    fresh.TradingClient = lambda **_kw: (_ for _ in ()).throw(RuntimeError("init fail"))
    assert fresh.TradingAgent(1000, use_simulation=False).use_simulation
    simulation = fresh.TradingAgent(1000, use_simulation=True)
    assert simulation.validate_risk({"symbol": "X", "price": "bad"}) is False
    with pytest.raises(ValueError): simulation.calculate_position_size("X", 10, 2)
    with pytest.raises(ValueError): simulation.calculate_position_size("X", 0, .2)
    assert simulation.execute_order({"symbol": "X", "side": "BUY", "quantity": 0, "price": 10})["status"] == "REJECTED_RISK"
    buy_order = simulation.generate_order("X", "BUY", 2, 10)
    assert simulation.execute_order(buy_order)["status"] == "FILLED_SIMULATED"
    sell_order = simulation.generate_order("X", "SELL", 2, 10)
    assert simulation.execute_order(sell_order)["status"] == "FILLED_SIMULATED"


