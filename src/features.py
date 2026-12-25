"""
src/features.py

Computes leak-free momentum, mean-reversion, volatility regime, and
cross-sectional ranking features aligned with triple-barrier labels in
data/processed/swing_labeled_all.parquet.

Saves the final feature matrix to data/processed/swing_features_all.parquet.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


INPUT_PATH = Path("data/processed/swing_labeled_all.parquet")
OUTPUT_PATH = Path("data/processed/swing_features_all.parquet")


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI using exponential smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def add_ticker_features(group: pd.DataFrame) -> pd.DataFrame:
    """Compute time-series technical features for a single ticker (sorted by Date)."""
    df = group.sort_values("Date").copy()
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"].replace(0, np.nan)

    # 1. Momentum features
    for w in (3, 5, 10, 20, 60):
        df[f"ret_{w}d"] = close.pct_change(w)

    ema_10 = close.ewm(span=10, adjust=False).mean()
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()
    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()

    df["ema_10_20_spread"] = (ema_10 - ema_20) / close
    df["ema_20_50_spread"] = (ema_20 - ema_50) / close
    df["dist_sma_20"] = (close - sma_20) / sma_20
    df["dist_sma_50"] = (close - sma_50) / sma_50

    # MACD (12, 26, 9) normalized by price
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist_norm"] = (macd - macd_signal) / close

    # 2. Mean-reversion features
    df["rsi_14"] = _compute_rsi(close, period=14)
    df["rsi_5"] = _compute_rsi(close, period=5)

    # Bollinger Band position & bandwidth (20-day, 2 std)
    bb_std = close.rolling(20).std()
    bb_upper = sma_20 + 2.0 * bb_std
    bb_lower = sma_20 - 2.0 * bb_std
    bb_range = (bb_upper - bb_lower).replace(0.0, np.nan)
    df["bb_pct_b"] = (close - bb_lower) / bb_range
    df["bb_width"] = bb_range / sma_20

    # Price z-score relative to 20-day rolling mean
    df["zscore_20d"] = (close - sma_20) / bb_std.replace(0.0, np.nan)

    # Stochastic %K (14-day)
    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    df["stoch_k_14"] = (close - low_14) / (high_14 - low_14).replace(0.0, np.nan)

    # Distance from 20-day and 60-day highs/lows
    df["dist_high_20d"] = (close - high.rolling(20).max()) / close
    df["dist_low_20d"] = (close - low.rolling(20).min()) / close
    df["dist_high_60d"] = (close - high.rolling(60).max()) / close

    # 3. Volatility regime features
    daily_ret = close.pct_change()
    df["vol_5d"] = daily_ret.rolling(5).std() * np.sqrt(252)
    df["vol_20d"] = daily_ret.rolling(20).std() * np.sqrt(252)
    df["vol_60d"] = daily_ret.rolling(60).std() * np.sqrt(252)
    df["vol_ratio_5_20"] = df["vol_5d"] / df["vol_20d"].replace(0.0, np.nan)
    df["vol_ratio_20_60"] = df["vol_20d"] / df["vol_60d"].replace(0.0, np.nan)

    if "ATR_14" in df.columns:
        df["atr_pct"] = df["ATR_14"] / close
        df["atr_pct_rank_60d"] = (
            df["atr_pct"]
            .rolling(60, min_periods=20)
            .apply(lambda s: pd.Series(s).rank(pct=True).iloc[-1], raw=False)
        )

    # Intraday range & volume surge
    df["intraday_range_pct"] = (high - low) / close
    vol_ma_20 = volume.rolling(20).mean()
    df["rel_volume_20d"] = volume / vol_ma_20.replace(0.0, np.nan)

    # 4. Short-term price action (candle body vs range)
    candle_range = (high - low).replace(0.0, np.nan)
    df["close_loc_in_bar"] = (close - low) / candle_range

    return df


def add_cross_sectional_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rank key features across all tickers on each trading date (0 to 1)."""
    rank_cols = [
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "rsi_14",
        "vol_20d",
        "rel_volume_20d",
        "atr_pct",
    ]
    for col in rank_cols:
        if col in df.columns:
            df[f"{col}_cs_rank"] = df.groupby("Date")[col].rank(pct=True)
    return df


def build_features(
    input_path: Path = INPUT_PATH,
    output_path: Path = OUTPUT_PATH,
    drop_na_features: bool = True,
) -> pd.DataFrame:
    """Load labeled data, compute features, and save to Parquet."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_parquet(input_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    # Compute per-ticker time-series features
    df = df.groupby("Ticker", group_keys=False).apply(add_ticker_features)

    # Compute same-day cross-sectional rankings across the ticker universe
    df = add_cross_sectional_features(df)

    # Identify generated feature columns for reporting / cleaning
    base_cols = {
        "Date",
        "Ticker",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "ATR_14",
        "Entry_Price",
        "Exit_Price",
        "Upper_Barrier",
        "Lower_Barrier",
        "Days_Held",
        "Realized_Return",
        "Exit_Date",
        "Label",
    }
    feature_cols = [c for c in df.columns if c not in base_cols]

    if drop_na_features:
        before = len(df)
        df = df.dropna(subset=feature_cols).reset_index(drop=True)
        print(f"Dropped {before - len(df):,} warmup/NaN feature rows.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print(f"Saved {len(df):,} rows x {len(feature_cols)} features -> {output_path}")
    print(f"Labeled rows ready for modeling: {df['Label'].notna().sum():,}")
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leak-free swing ML features.")
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--keep-na",
        action="store_true",
        help="Keep initial warmup rows containing NaNs.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_features(
        input_path=args.input,
        output_path=args.output,
        drop_na_features=not args.keep_na,
    )