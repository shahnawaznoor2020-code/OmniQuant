# OmniQuant — Project Context and AI Handoff

This document is the technical handoff for a developer or AI continuing work on OmniQuant. Read it together with `README.md`; this file describes the current implementation and its known limits, not an aspirational target architecture.

## 1. Project purpose

OmniQuant is an academic, safe-by-default trading **simulation** that demonstrates ten connected experiments: an autonomous trading agent, declarative policy rules, BFS/DFS routing, a 3×3 server layout optimizer, adversarial Minimax slicing, continuous and multi-asset fuzzy logic, a neuro-fuzzy learner, supervised/unsupervised market learning, and financial sentiment analysis.

The central workflow accepts synthetic market ticks, calculates indicators and model outputs, applies risk gates, selects an execution schedule, submits simulated or paper orders, and persists telemetry to SQLite for the Streamlit dashboard. It is not a production trading platform or investment advice.

## 2. Current system architecture

```text
Synthetic tick (symbol, price, volume, spread, optional headline)
  │
  ├─ Validate market values; append price history
  ├─ RSI / MACD / rolling volatility
  ├─ Liquidity perceptron + K-Means market regime
  ├─ Trained neuro-fuzzy adjustment + multi-asset fuzzy allocation
  ├─ FinBERT interface or deterministic offline sentiment
  ├─ Drawdown sizing + portfolio and declarative rule validation
  ├─ Minimax child-order schedule; revalidate every slice
  ├─ Verify BFS and DFS routes
  ├─ Simulated ledger or Alpaca paper client
  └─ SQLite trades, indicator telemetry, sentiment and risk records

Streamlit dashboard ── Redis shared kill switch / sentiment cache
                   └── SQLite state fallback when Redis is unavailable
```

The main tick method is asynchronous. SQLite operations, sentiment/cache calls, kill-switch checks, and broker submissions are dispatched with `asyncio.to_thread` so synchronous I/O does not block the event loop. Small indicator, fuzzy, and route calculations still run synchronously in the tick coroutine.

## 3. Directory and file guide

```text
.
├── .env.example                    # Safe example configuration; no credentials
├── .gitignore                      # Ignores env, DB, caches, build artifacts
├── docker-compose.yml              # Optional Redis 7 with append-only persistence
├── requirements.txt                # Direct runtime and test dependencies
├── README.md                       # User setup, run commands, overview, viva prep
├── PROJECT_CONTEXT.md              # This developer/AI handoff
├── omniquant.db                    # Runtime SQLite file; generated/updated locally
├── src/
│   ├── __init__.py
│   ├── config.py                   # .env parsing, defaults, validation, settings singleton
│   ├── database.py                 # SQLite schema, migration, CRUD helpers
│   ├── ai_models/
│   │   ├── __init__.py
│   │   ├── logic_engine.py         # Trade policy and safety validation
│   │   ├── finbert_nlp.py          # FinBERT wrapper, fallback sentiment, TTL cache
│   │   ├── dual_neural_net.py      # Liquidity perceptron and K-Means regimes
│   │   └── neuro_fuzzy.py          # Indicators, fuzzy FIS, multi-asset FIS, ANN hybrid
│   ├── engine/
│   │   ├── __init__.py
│   │   └── main_loop.py            # OmniQuantMasterEngine; demo; asynchronous tick pipeline
│   ├── execution/
│   │   ├── __init__.py
│   │   ├── alpaca_client.py        # TradingAgent; simulation ledger / paper client
│   │   └── dark_pool.py            # Two-ply Minimax child-order scheduler
│   ├── infrastructure/
│   │   ├── __init__.py
│   │   ├── graph_router.py         # Directed gateway graph, BFS, DFS, latency
│   │   └── chassis_optimizer.py    # Weighted-distance 3×3 slot heuristic
│   └── ui/
│       ├── __init__.py
│       └── dashboard.py            # Streamlit dashboard and persistent stop controls
└── tests/
    ├── __init__.py
    ├── test_infrastructure.py     # TC-01–03 plus SQLite persistence check
    ├── test_ai_models.py          # TC-04–10
    ├── test_execution.py          # TC-11–13
    └── test_ui.py                 # TC-14–15, Streamlit AppTest and stop propagation
```

Python bytecode caches and pytest/coverage artifacts may also exist locally; they are generated files and are not part of the source architecture.

## 4. Module contracts and experiment mapping

| Experiment | Main implementation | Input | Main output / integration |
|---|---|---|---|
| 1. Autonomous trading agent | `src/execution/alpaca_client.py`, `TradingAgent` | Current equity, cash, positions, price, allocation target | Drawdown-scaled integer shares; internal risk validation; simulation fill or paper submission |
| 2. Declarative logic rules | `src/ai_models/logic_engine.py`, `DeclarativeRuleEngine.validate_trade` | Proposed side/quantity/price and portfolio/safety state | `{approved, violations, rules_checked}`; gate before execution |
| 3. BFS/DFS route search | `src/infrastructure/graph_router.py` | Directed graph, source and destination | Path, hop count, computed latency, found flag |
| 4. Chassis layout | `src/infrastructure/chassis_optimizer.py` | Nine server dictionaries with traffic weights | Grid, weighted score, estimated latency, improvement |
| 5. Dark-pool execution | `src/execution/dark_pool.py`, `DarkPoolMinimaxEngine` | Integer shares and spread | A schedule of integer child orders; invariant `sum(schedule) == total_shares` |
| 6. Continuous fuzzy controller | `src/ai_models/neuro_fuzzy.py`, `ContinuousFuzzyController` | RSI, MACD histogram, volatility | Smooth bounded allocation score |
| 7. Multi-asset FIS | `src/ai_models/neuro_fuzzy.py`, `MultiAssetFIS` | Per-symbol RSI/MACD/volatility | Asset weights with total at or below the specified exposure ceiling |
| 8. Hybrid neuro-fuzzy | `src/ai_models/neuro_fuzzy.py`, `HybridNeuroFuzzy` | `[returns, spread, volume, volatility, momentum]` and targets | Learned fuzzy-parameter adjustment and allocation; NumPy fallback without PyTorch |
| 9. Dual learning | `src/ai_models/dual_neural_net.py` | Spread/volume labels; market feature vectors | Liquidity class and K-Means regime |
| 10. Financial sentiment | `src/ai_models/finbert_nlp.py`, `FinBERTSentimentAnalyzer` | Financial headline | Polarity in `[-1, 1]`, provider label, cached score and staleness state |

The multi-asset FIS now participates in each main-engine tick. Demo initialization trains the neuro-fuzzy model on deterministic synthetic feature/target data, and logs first/last loss for visible demonstration.

## 5. Tick pipeline in `OmniQuantMasterEngine`

Entry point: `src/engine/main_loop.py`.

1. Refresh emergency stop state from Redis; fall back to SQLite state. When safety state cannot be read from a connected Redis instance, fail closed.
2. Reject invalid market values (price must be positive; volume and spread must be finite and non-negative).
3. Append the current price to that symbol’s local history and calculate RSI, MACD, and rolling volatility.
4. Classify liquidity with the perceptron and classify regime with K-Means.
5. Infer per-asset fuzzy scores, multi-asset weights, and the selected asset’s neuro-fuzzy score.
6. Analyze a provided headline; cache sentiment for `SENTIMENT_TTL`. Stale sentiment contributes score zero and is logged/persisted.
7. Blend sentiment into allocation, cap at configured position percent, and compute drawdown-adjusted share target.
8. Validate the proposed order through logic rules and circuit-breaker/kill-switch state.
9. Build Minimax schedule using the current spread. Check both required routes before submitting.
10. Submit each positive child slice individually. The `TradingAgent` revalidates position, cash, drawdown, and stop rules for each slice. A rejected child stops the remaining schedule.
11. Persist accepted execution, sentiment, risk events, and telemetry; return a tick result dictionary.

`run_demo_simulation()` processes a deterministic scenario list (up to six scenarios by default); `--steps` changes how many are processed. The engine also prints the learned fallback loss and chassis metric. `python -m src.engine.main_loop` and `--demo` currently both run the simulation workflow; there is no live market-feed loop.

## 6. Safety, execution modes, and fallbacks

- Simulation is enabled by default in the engine. `TradingAgent` falls back to its in-memory ledger when credentials/client initialization are unavailable.
- When a broker client is explicitly enabled, `TRADING_MODE` is constrained to paper/simulation and the Alpaca client is constructed with paper mode. The live-money path is not implemented.
- Before an order can execute, the rules require valid finite positive values, valid side, no kill switch/circuit breaker, per-symbol position under the cap, sufficient cash after a buy, and a sell no larger than the held position.
- The agent recalculates the portfolio using per-symbol last marks; each Minimax slice rechecks risk with current internal position and cash values.
- On emergency stop, the engine persists state, attempts paper order cancellation and position closure when broker-backed, and liquidates its simulation positions using last known marks. A dashboard stop is consumed by the engine on the next tick.
- Redis keys: `omniquant:sentiment:score` (TTL) and `omniquant:killswitch` (persistent `1`/`0`). SQLite `system_state` provides the emergency-stop fallback; the sentiment cache has in-memory TTL fallback.
- FinBERT falls back to a deterministic finance-word sentiment heuristic if Transformers/model loading is unavailable. Fallback output identifies `deterministic_simulation` as its provider.
- Neuro-fuzzy training uses PyTorch when installed; otherwise it uses a NumPy linear-regression fallback. It is not an equivalent neural network implementation.
- Invalid prices, model data, scores, and orders should be rejected or raise explicit errors; errors must never be transformed into a buy order.

## 7. Configuration and dependencies

Configuration is loaded in `src/config.py` through `python-dotenv` and environment variables. `.env.example` contains blank Alpaca keys and safe paper/simulation defaults:

```env
ALPACA_API_KEY=
ALPACA_SECRET_KEY=
ALPACA_BASE_URL=https://paper-api.alpaca.markets
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
SQLITE_DATABASE=omniquant.db
TRADING_MODE=paper
SIMULATION_MODE=true
MAX_POSITION_PERCENT=0.25
MIN_CASH_PERCENT=0.10
SENTIMENT_TTL=300
LOG_LEVEL=INFO
```

Dependencies in `requirements.txt`: python-dotenv, NumPy, pandas, scikit-learn, PyTorch, Transformers, Redis client, Alpaca-Py, Streamlit, Plotly, pytest, pytest-cov, and uvloop on non-Windows platforms. Some large/external integrations are optional in operation because safe fallbacks exist. Install declared dependencies with:

```bash
python -m pip install -r requirements.txt
```

Optional Redis 7 service:

```bash
docker compose up -d redis
docker compose ps
docker compose down
```

## 8. Database records

SQLite schema and accessors are in `src/database.py`. Connections use parameterized statements and short-lived connections with a busy timeout.

- `trade_executions`: timestamp, symbol, side, quantity, price, order type, strategy, regime, sentiment, allocation, latency, slippage, status, broker order ID.
- `system_telemetry`: timestamp, equity, cash, daily P&L, active positions, BFS/DFS latency, chassis score, regime, sentiment, RSI, MACD histogram, volatility, allocation, liquidity label, regime label, kill-switch state.
- `risk_events`: timestamp, event type, optional symbol, details, action taken.
- `sentiment_history`: timestamp, headline/status note, score, label, stale flag.
- `system_state`: persistent key/value state including offline kill switch.
- `infrastructure_tests`: optional infrastructure test observations.

`initialize_database()` creates tables and migrates newly added telemetry columns into earlier DBs. Default file is `omniquant.db`, override with `SQLITE_DATABASE` or API `db_path` arguments. Tests use temporary databases.

## 9. Dashboard behavior

`src/ui/dashboard.py` renders KPI metrics, candlesticks, buy/sell markers, equity and sentiment history, infrastructure routes, chassis heatmap, AI metrics, and execution table. With no executions it draws deterministic sample candles and labels an empty equity/sentiment graph. The halt/reset control writes to SQLite and tries Redis; the engine polls this state before the next tick. `SQLITE_DATABASE` selects the DB for Streamlit startup and enables isolated UI tests.

Start it with:

```bash
streamlit run src/ui/dashboard.py
```

## 10. Tests and current verification

Run:

```bash
pytest tests/ -v --tb=short
pytest --cov=src tests/
```

Test mapping:

- `test_infrastructure.py`: TC-01 BFS, TC-02 DFS, TC-03 chassis, SQLite persistence.
- `test_ai_models.py`: TC-04 logic, TC-05 fuzzy/indicators, TC-06 neuro-fuzzy training, TC-07 perceptron, TC-08 clustering, TC-09 deterministic sentiment, TC-10 TTL staleness.
- `test_execution.py`: TC-11 Minimax, TC-12 position sizing/drawdown, TC-13 asynchronous tick and SQLite integration.
- `test_ui.py`: TC-14 dashboard data and actual Streamlit startup/halt/reset; TC-15 rule rejection and persisted emergency state blocking an engine tick.

Last recorded final audit: 18 tests passed; coverage was 77% overall and 83% for the dashboard. `compileall` passed. Three demo ticks ran with a temporary SQLite DB; neuro-fuzzy fallback MSE decreased from 3.73484 to 0.18942. Windows emitted non-failing joblib CPU-detection and pytest cache warnings.

## 11. Known verification limits

In the final audit environment, Streamlit and Plotly were installed (Plotly and pytest-cov were installed during verification). PyTorch, Transformers, Redis, and Alpaca-Py were unavailable. Therefore:

- The NumPy neuro-fuzzy fallback passed; actual PyTorch model training was not verified.
- Deterministic sentiment and staleness passed; downloading/loading `ProsusDE/finbert` was not verified.
- Offline Redis fallback and SQLite kill-switch propagation passed; an actual Redis server was not tested.
- Simulation execution passed; Alpaca paper API order placement/cancellation/liquidation was not tested.
- Dashboard AppTest executed without exceptions and exercised halt/reset controls. Plot rendering was tested in the Streamlit app runtime, but not visually reviewed in a browser.

Do not upgrade any of these statements to “tested” unless that integration is run in an environment that has the required dependency/service/credentials.

## 12. Handoff guidance for another AI

1. Start in the workspace root and read this file plus `README.md`.
2. Preserve simulation/paper-only defaults; do not introduce real-money execution.
3. Inspect current module behavior before replacing code. Several modules already exist and are connected; avoid recreating or duplicating them.
4. Keep order safety centralized: internal portfolio state, logic rules, circuit breaker, persistent kill switch, route availability, then execution.
5. When changing DB schema, update `initialize_database()` migration logic and tests that use temporary DBs.
6. When changing pipeline results shown by the dashboard, update telemetry persistence and dashboard rendering together.
7. Use deterministic synthetic data and temporary databases in tests; avoid live APIs or external downloads.
8. Run the focused test module after a change, then full tests and coverage before stating completion.
9. Report implemented, tested, partially tested, and unavailable external integrations separately. Current verified environment has the limits in Section 11.
10. Do not claim live-market behavior, live FinBERT loading, Redis service operation, or Alpaca paper submission unless it is actually verified.

## 13. Quick commands

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
python -m pip install -r requirements.txt
docker compose up -d redis
python -m src.engine.main_loop --demo
python -m src.engine.main_loop --demo --steps 3
streamlit run src/ui/dashboard.py
pytest tests/ -v --tb=short
pytest --cov=src tests/
```
