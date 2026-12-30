# OmniQuant

OmniQuant is a modular academic trading simulation that combines ten AI, soft-computing, graph-search, optimization, and execution experiments in one asynchronous market-tick pipeline. It is **safe by default**: simulation is enabled, any Alpaca connection is restricted to paper trading, and every proposed buy must pass portfolio and logic rules. It is a demonstration project, not investment advice or production trading software.

For a detailed developer/AI handoff covering module interfaces, data flow, safety behavior, tests, known limits, and continuation guidance, read [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).

## Academic Project Notice

This repository presents an **Artificial Intelligence and Soft Computing (AISC) Mini Project** developed for educational and research purposes. All experiments, validations, and performance demonstrations in this project have been executed **exclusively on historical market datasets and deterministic synthetic simulations**. It has **not** been tested, validated, or deployed on live, real-time, or current market data, and no real-money brokerage execution is performed. The results should not be interpreted as financial advice or as an indicator of live-market performance.

## Architecture

```text
Synthetic 1-minute bars
        │
        ├── RSI / MACD / volatility ── liquidity perceptron + regime K-Means
        │                                      │
        ├── FinBERT or labelled fallback ──────┤
        │                                      ▼
        └────────────────────────────── fuzzy / neuro-fuzzy allocation
                                               │
                                    drawdown + portfolio risk
                                               │
                                     declarative rule gate
                                               │
                           Minimax slicing ── BFS/DFS route check
                                               │
                                    simulated / Alpaca paper
                                               │
                     SQLite trades, indicators, sentiment, telemetry
                                               │
                                  Streamlit + Plotly dashboard

Redis: cached sentiment (300 second TTL) and shared emergency-stop state.
SQLite/process memory: offline fallbacks for persistence and control state.
```

## Project structure

```text
.
├── .env.example
├── .gitignore
├── docker-compose.yml
├── requirements.txt
├── README.md
├── PROJECT_CONTEXT.md
├── omniquant.db                 # Created automatically at runtime (gitignored)
├── data/
│   └── historical_ohlcv_2026-09-09_to_2026-10-06.csv
├── scripts/
│   └── run_historical_simulation.py
├── src/
│   ├── config.py
│   ├── database.py
│   ├── ai_models/
│   │   ├── logic_engine.py
│   │   ├── finbert_nlp.py
│   │   ├── dual_neural_net.py
│   │   └── neuro_fuzzy.py
│   ├── engine/main_loop.py
│   ├── execution/
│   │   ├── alpaca_client.py
│   │   └── dark_pool.py
│   ├── infrastructure/
│   │   ├── graph_router.py
│   │   └── chassis_optimizer.py
│   └── ui/dashboard.py
└── tests/
    ├── test_ai_models.py
    ├── test_coverage_paths.py
    ├── test_execution.py
    ├── test_infrastructure.py
    └── test_ui.py
```

## The ten experiments

| # | Objective | Algorithm | Input → Output | Integration |
|---|---|---|---|---|
| 1. Autonomous trading agent | Size orders with portfolio and drawdown limits | Drawdown tier sizing; Alpaca paper client or simulation ledger | Equity, cash, positions, price → share quantity and execution status | Supplies proposed orders to the logic gate and executes approved Minimax slices |
| 2. Declarative logic engine | Block unsafe or invalid trades | Ordered rule checks for kill switch, circuit breaker, position cap, cash reserve, and order sanity | Order plus portfolio state → approval and violations | Runs before any order is submitted |
| 3. Gateway router | Find payment/execution routes | BFS minimum-hop routing and cycle-safe DFS | Directed gateway graph → route, hop count, latency, found flag | Required routes are checked before submission and reported in telemetry |
| 4. Chassis optimizer | Reduce weighted cable distance to the center | Greedy weighted-distance heuristic on a 3×3 grid | Nine server traffic weights → layout, score, estimated latency, improvement | Layout and score are shown on the dashboard |
| 5. Dark-pool execution | Split blocks under an adversarial cost model | Two-ply Minimax over equal, front-loaded, back-loaded, and iceberg schedules | Integer share count and spread → child slices whose sum equals the order | The engine validates and submits the selected slices individually |
| 6. Continuous fuzzy controller | Turn indicators into a bounded allocation score | Gaussian memberships and weighted Sugeno-style rules | RSI, MACD histogram, volatility → score in [0, 1] | Feeds portfolio sizing |
| 7. Multi-asset fuzzy system | Allocate exposure across assets | Per-asset fuzzy scores scaled to a total exposure cap | Asset indicator map → normalized weights with total ≤ 1 | Provides a portfolio-level fuzzy allocation API |
| 8. Hybrid neuro-fuzzy model | Adapt fuzzy parameters from learned features | PyTorch ANN adjusts RSI and volatility membership parameters; NumPy linear fallback if PyTorch is absent | Returns, spread, volume, volatility, momentum → adjustment and fuzzy allocation | Adjusts fuzzy inference before risk controls |
| 9. Dual learning | Classify liquidity and discover regimes | Supervised perceptron plus unsupervised K-Means | Spread/volume and market feature vectors → liquidity label and regime cluster | Regime and liquidity outputs accompany allocation and telemetry |
| 10. Financial sentiment | Score financial headlines locally | Prosus FinBERT; deterministic labelled fallback if unavailable | Headline → polarity in [-1, 1] | Sentiment is cached in Redis with TTL and modulates allocation only when fresh |

## Installation

Use Python 3.11 or newer.

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Redis (optional)

Redis is used for shared kill-switch state and transient sentiment. It is not required to run the application; SQLite and memory fallbacks are used when unavailable.

```bash
docker compose up -d redis
docker compose ps
docker compose logs redis
```

Stop Redis with `docker compose down`. The named `redis_data` volume preserves append-only Redis data. To remove that data intentionally, use `docker compose down -v`.

## Configuration

Copy `.env.example` to `.env`. Simulation is enabled by default. Set both Alpaca keys only when paper API access is needed. `TRADING_MODE` is constrained to paper/simulation; the client never selects a live account. Risk settings cap each position and preserve a minimum cash reserve. Do not commit `.env` or credentials.

Important variables: `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, `ALPACA_BASE_URL`, `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB`, `SQLITE_DATABASE`, `TRADING_MODE`, `SIMULATION_MODE`, `MAX_POSITION_PERCENT`, `MIN_CASH_PERCENT`, `SENTIMENT_TTL`, and `LOG_LEVEL`.

## Run the project

Run the deterministic synthetic demo:

```bash
python -m src.engine.main_loop --demo
```

Run the main module (currently the same simulation workflow):

```bash
python -m src.engine.main_loop
```

Choose the number of demo bars with `--steps`, for example `--demo --steps 6`.

Launch the dashboard in another terminal:

```bash
streamlit run src/ui/dashboard.py
```

The dashboard reads SQLite records, shows synthetic candles until recorded prices exist, and writes the emergency stop to Redis and SQLite. The engine checks that state before processing a tick. Reset the stop explicitly from the dashboard before resuming.

### Replay historical market data

Replay the bundled 20-session daily OHLCV sample for AAPL, MSFT, and NVDA through the simulation engine:

```bash
python -m scripts.run_historical_simulation
```

The first ten sessions warm up the indicators; the next ten are replayed in date order. Market bars and timestamped simulation telemetry are saved to SQLite, and the dashboard's **Market symbol** chart uses those OHLC bars to show the earlier price trend. The CSV was compiled from [AAPL](https://stockanalysis.com/stocks/aapl/history/), [MSFT](https://stockanalysis.com/stocks/msft/history/), and [NVDA](https://stockanalysis.com/stocks/nvda/history/) historical pages, covering September 9 through October 6, 2026. The replay uses closing prices as tick prices and an assumed $0.01 spread; it is a historical simulation, not broker execution or a market-impact backtest.

## Tests and coverage

```bash
pytest tests/ -v --tb=short
pytest --cov=src tests/
```

The tests use deterministic data, a temporary SQLite database, simulated execution, and offline sentiment. They do not verify a live Redis server, downloaded FinBERT weights, or Alpaca paper API credentials.

## Troubleshooting

| Symptom | Resolution |
|---|---|
| Redis connection warning | Start Redis with `docker compose up -d redis`, or continue with SQLite/memory fallback. |
| Sentiment says `SENTIMENT_STALE` | Submit a fresh headline or allow technical indicators to drive allocation; stale sentiment contributes zero. |
| FinBERT download/model load fails | The deterministic fallback is selected automatically; its provider is labelled `deterministic_simulation`. |
| Alpaca client initialization fails | Confirm both keys and paper endpoint; simulation fallback remains available. |
| `ModuleNotFoundError: src` | Run commands from the project root with the virtual environment active. |
| Dashboard is empty | Run the demo once to populate telemetry, trades, and sentiment records. |
| Kill switch remains active | Reset it in the dashboard; the reset is persisted to Redis/SQLite for the engine. |
| pytest cache or CPU-count warning on Windows | These are environment warnings; investigate only if a test itself fails. |

## Viva preparation

1. **BFS:** Why does breadth-first search return a minimum-hop route in an unweighted graph?
2. **DFS:** How does the router avoid cycles, and when is DFS useful for route discovery?
3. **Heuristic optimization:** What objective does the chassis heuristic minimize, and why are high-traffic servers assigned near the center?
4. **Minimax:** What do the maximizing and minimizing players represent, and how is the share-conservation invariant maintained?
5. **Fuzzy logic:** How do membership functions and defuzzification turn RSI, MACD, and volatility into a smooth allocation score?
6. **ANN:** What market features enter the network, what does it learn, and how is training loss evaluated?
7. **Perceptron:** How do spread and volume distinguish high- from low-liquidity observations?
8. **Clustering:** How does K-Means discover regimes without labels, and how are clusters ordered by volatility?
9. **FinBERT:** What financial-language task does FinBERT solve, and how are class probabilities converted to polarity?
10. **Redis:** Why cache sentiment and a kill switch in Redis, and what happens when Redis is unavailable?
11. **SQLite:** Which execution and telemetry records are persisted, and why are SQL parameters used?
12. **asyncio:** How does the asynchronous engine coordinate market ticks, and which operations can still block the event loop?
13. **Alpaca:** Why is the broker configured for paper trading, and what is the offline simulation fallback?
14. **Streamlit:** How does the dashboard obtain data and communicate emergency stop state to the engine?
15. **Risk management:** How do drawdown sizing, cash reserve, position caps, circuit breaker, and kill switch interact?
16. **System architecture:** How are the ten experiments connected from market data through execution and persistence?
17. **Integration:** What checks prevent stale sentiment, failed routing, invalid orders, or missing safety state from causing an unintended trade?

## Safety and limitations

This is an academic simulation. The default path does not submit broker orders. If paper credentials are configured and simulation is disabled in application code, the Alpaca client uses the paper endpoint only. No model, backtest, or simulated result guarantees future performance. Review and test every change before any external paper-account use.

## License

This project is licensed under the [MIT License](LICENSE).
