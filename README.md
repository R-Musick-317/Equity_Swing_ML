# Equity Swing ML

An end-to-end machine learning pipeline for identifying multi-day equity swing-trading setups using daily market data (`yfinance`), modular Python feature engineering, walk-forward validation, and Power BI performance reporting.

---

## Project Goal

Build a disciplined, leak-free classification pipeline that predicts whether a stock will achieve a risk-adjusted positive return over a **3-to-10 trading day swing horizon**, outperforming a passive buy-and-hold benchmark on a risk-adjusted basis (Sharpe Ratio and Maximum Drawdown) after accounting for realistic transaction costs.

### Core Objectives
1. **Predict Asymmetric Upside:** Frame the problem as a classification task (e.g., *Does Ticker X gain $\ge 2.5\%$ within the next 5 trading days before hitting a $-1.5\%$ stop-loss?*) rather than raw price regression.
2. **Eliminate Lookahead Bias:** Enforce strict point-in-time feature calculations and walk-forward time-series validation.
3. **Separate Signal from Execution:** Maintain modular Python scripts for data ingestion, feature generation, modeling, and backtesting so strategy rules can be iterated independently.
4. **Actionable Reporting:** Export daily model probabilities, feature drivers, and historical equity curves to Power BI for visual tracking.

---

## Architecture & Pipeline Flow

1. **Ingestion (`src/ingest.py`):** Fetches adjusted daily OHLCV data for target equities and market context tickers (`^GSPC`, `^IXIC`, `^VIX`) via `yfinance`, caching locally in Parquet format.
2. **Feature Engineering (`src/features.py`):** Computes strictly backward-looking technical, momentum, volatility, and relative-strength features (e.g., RSI, ATR-normalized distance from moving averages, volume z-scores, and benchmark relative strength).
3. **Target Labeling (`src/targets.py`):** Generates forward-looking swing labels using triple-barrier or fixed-horizon return thresholds.
4. **Model Training (`src/train.py`):** Trains tree-based and linear classifiers (`scikit-learn` / `XGBoost`) using expanding or rolling `TimeSeriesSplit` walk-forward validation.
5. **Backtesting (`src/backtest.py`):** Simulates trade execution on out-of-sample predictions, incorporating slippage/commissions and computing Win Rate, Profit Factor, CAGR, Sharpe Ratio, and Max Drawdown.
6. **Live Scoring & BI Export (`src/predict.py`):** Scores the latest market close and outputs clean tables to `data/exports/` for Power BI consumption.

---

## Tech Stack

* **Language:** Python 3.11+
* **Data & Storage:** `yfinance`, `pandas`, `numpy`, `pyarrow` (Parquet)
* **Modeling:** `scikit-learn`, `xgboost`
* **Visualization:** Microsoft Power BI (custom metrics & equity curve tracking)

---

## Roadmap

- [ ] **Phase 1 — Foundation:** Set up repo structure, `config.yaml`, and local Parquet caching in `src/ingest.py`.
- [ ] **Phase 2 — Features & Targets:** Implement backward-looking technical/regime features and 5-day swing target labels with unit tests confirming zero data leakage.
- [ ] **Phase 3 — Baseline Model:** Train a baseline Logistic Regression and Random Forest classifier with walk-forward validation.
- [ ] **Phase 4 — Backtest & Benchmark:** Evaluate out-of-sample signals against `SPY` buy-and-hold, incorporating transaction costs and probability thresholds.
- [ ] **Phase 5 — Daily Scoring & Power BI:** Automate end-of-day scoring and connect `data/exports/` to a Power BI dashboard.

---

## Quickstart

```bash
# 1. Create and activate conda environment
conda create -n swing_ml_env python=3.11 -y
conda activate swing_ml_env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Pull initial historical data
python -m src.ingest