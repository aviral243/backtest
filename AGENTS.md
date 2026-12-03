# Engineering & Quantitative Guardrails (`stratbt`)

These rules are non-negotiable for every session and contribution in `aviral243/strategy-backtest`.

## Project Context
* **Market & Universe:** Indian equities (NSE cash market), liquid NSE stocks (e.g., Nifty 50 / Nifty 100 / Nifty 200), long-only initially.
* **Trading Horizon:** Multi-day / swing trading (**2 to 15 trading days**). Not intraday or HFT.
* **Data Granularity (Milestone 1):** End-of-Day (EOD) daily OHLCV bars stored in local Parquet under `STRATBT_DATA_DIR` (default `./data`).

## Non-Negotiable Rules

1. **No Same-Bar Execution (Strict $T+1$ Fills):**
   * Any signal computed using Day $T$ close data **must** execute at Day $T+1$ open (or later). Never execute on Day $T$ close.

2. **Untouched Holdout Window:**
   * The most recent **2 years** of market data are reserved as a frozen holdout set (configured in `config.py`). All exploratory research, IC checks, and parameter work must run strictly on the training window.

3. **Indian Market Cost & Gap-Fill Model:**
   * Never assume zero commissions. Default round-trip friction for NSE equity delivery is **30 bps** (configurable, range 25–35 bps) to cover 0.1% buy + 0.1% sell STT, stamp duty, exchange fees, and slippage.
   * Any stop-loss logic must fill at the **gap-open price** if the next session opens beyond the stop level.

4. **Automated Anti-Lookahead Testing:**
   * Every signal computation must be deterministic and pass an automated `pytest` look-ahead test: appending synthetic future rows to the input DataFrame must not change any historical signal value by even a single decimal.

5. **Auditability Over Black Boxes:**
   * Backtest runs must support exporting a trade-level audit CSV (`symbol`, `signal_date`, `fill_date`, `fill_price`, `exit_date`, `exit_price`, `gross_pnl`, `costs`, `net_pnl`) so trades can be spot-checked against external charts.

6. **Code Organization & OOP Balance:**
   * **Use classes for cohesive state, lifecycles, and swappable contracts:** Components that own configuration, I/O handles, or multi-step behavior—such as `DataProvider` implementations (`YFinanceProvider`, future `NSEBhavcopyProvider`), `ParquetStore`, `CostModel`, and `BacktestEngine`—must be implemented as classes with clear methods rather than free-floating functions passing state around. Use `@dataclass(frozen=True)` for structured configs and results (e.g., `StoreConfig`, `BacktestConfig`).
   * **Use pure functions for stateless math:** Small, side-effect-free calculations (e.g., EWMA transforms, volatility scaling, RankIC) should stay plain functions inside focused modules—do not wrap a 15-line stateless transform in a single-method `Calculator` class.
   * **No speculative abstraction:** Keep inheritance flat (max 1 level; prefer `Protocol` + composition over deep base-class hierarchies). Do not introduce factories, registries, plugin loaders, or extra wrapper layers until at least two concrete implementations genuinely require them.

7. **Codebase & Data Hygiene:**
   * Keep Python modules small, typed, and single-purpose. Do not place core logic inside Jupyter notebooks (notebooks are strictly for visualization and audit).
   * Never commit raw/curated market data (`data/`, `*.parquet`, `*.csv`), virtual environments (`.venv/`), or secrets (`.env`).
   * Run `uv run pytest` after every code change and ensure all tests pass before finishing a task.
