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

```mermaid
flowchart TD
    %% Styling
    classDef config fill:#f3f4f6,stroke:#4b5563,stroke-width:2px,color:#111827
    classDef data fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    classDef script fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    classDef ml fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#4c1d95
    classDef output fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef test fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d

    %% Configuration & External Data
    CFG[("config/config.yaml<br/>Tickers, Windows, Thresholds")]:::config
    YF(("yfinance API<br/>Daily Adjusted OHLCV<br/>+ ^GSPC, ^IXIC, ^VIX")):::data

    %% Phase 1: Ingestion
    subgraph P1 ["1. Data Ingestion Layer"]
        ING["src/ingest.py<br/>Fetch, Standardize & Cache"]:::script
        RAW[("data/raw/*.parquet<br/>Immutable Daily OHLCV")]:::data
        YF --> ING
        CFG -.-> ING
        ING --> RAW
    end

    %% Phase 2: Feature & Target Engineering
    subgraph P2 ["2. Feature & Target Engineering"]
        FEAT["src/features.py<br/>Backward-Looking Features:<br/>RSI, ATR-Dist, Vol Z-Score, Rel Strength"]:::script
        TARG["src/targets.py<br/>Forward Triple-Barrier Labels:<br/>+2.5% TP vs -1.5% SL (5-Day Horizon)"]:::script
        TEST["tests/test_no_leakage.py<br/>Unit Test: Zero Lookahead Bias"]:::test
        PROC[("data/processed/<br/>Feature Matrix & Labels")]:::data

        RAW --> FEAT
        RAW --> TARG
        CFG -.-> FEAT
        CFG -.-> TARG
        FEAT --- TEST
        FEAT --> PROC
        TARG --> PROC
    end

    %% Phase 3: Modeling & Validation
    subgraph P3 ["3. Model Training & Validation"]
        TRAIN["src/train.py<br/>Walk-Forward TimeSeriesSplit<br/>Logistic Regression / Random Forest / XGBoost"]:::ml
        MOD[("models/*.joblib<br/>Trained Classifiers & Scalers")]:::ml

        PROC --> TRAIN
        TRAIN --> MOD
    end

    %% Phase 4: Backtesting & Evaluation
    subgraph P4 ["4. Simulation & Evaluation"]
        BT["src/backtest.py<br/>Out-of-Sample Execution + Slippage/Fees<br/>Metrics: Sharpe, Max DD, Win Rate vs SPY"]:::ml
        TRAIN -->|OOS Predictions| BT
    end

    %% Phase 5: Daily Scoring & BI Reporting
    subgraph P5 ["5. Daily Scoring & Power BI Reporting"]
        PRED["src/predict.py<br/>End-of-Day Live Setup Scoring"]:::script
        EXP[("data/exports/*.csv<br/>Signals, Probabilities & Equity Curve")]:::output
        PBI["powerbi/Equity_Swing_Dashboard.pbix<br/>Visual Performance & Signal Tracking"]:::output

        RAW -->|Latest Market Close| PRED
        MOD --> PRED
        PRED --> EXP
        BT --> EXP
        EXP --> PBI
    end
```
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