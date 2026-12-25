"""
src/labeling.py

Computes 14-day Wilder's ATR and 3-to-10-day triple-barrier swing-trading
labels from OHLCV files in data/raw/ and saves results to data/processed/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def load_ohlcv(file_path: Path) -> pd.DataFrame:
    """Load a Parquet or CSV OHLCV file and normalize columns/index."""
    if file_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(file_path)
    elif file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")

    # Standardize column casing first (e.g., yfinance lowercase variants)
    col_map = {c: c.capitalize() for c in df.columns}
    df = df.rename(columns=col_map)

    # Normalize Date index/column without leaving a duplicate Date column
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").set_index("Date", drop=True)
    else:
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        df.index.name = "Date"

    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{file_path.name} is missing required columns: {missing}")

    # Deduplicate any overlapping dates
    df = df[~df.index.duplicated(keep="last")]
    return df


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder's Average True Range (ATR) using exponential smoothing."""
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Wilder's smoothing corresponds to alpha = 1 / period
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def apply_triple_barrier(
    df: pd.DataFrame,
    ticker: str,
    atr_period: int = 14,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    min_days: int = 3,
    max_days: int = 10,
    use_next_open: bool = True,
) -> pd.DataFrame:
    """
    Generate triple-barrier swing labels for a single ticker.

    Signal is evaluated at the close of day t using ATR[t].
    If use_next_open=True, entry occurs at Open[t + 1]; otherwise Close[t].
    Barriers are monitored across days [t + 1, ..., t + max_days].

    Labels:
         1 -> Upper barrier (profit-take) hit first
        -1 -> Lower barrier (stop-loss) hit first
         0 -> Vertical barrier (time exit at max_days) reached
    """
    out = df.copy()
    out["Ticker"] = ticker
    out[f"ATR_{atr_period}"] = compute_atr(out, period=atr_period)

    opens = out["Open"].to_numpy(dtype=np.float64)
    highs = out["High"].to_numpy(dtype=np.float64)
    lows = out["Low"].to_numpy(dtype=np.float64)
    closes = out["Close"].to_numpy(dtype=np.float64)
    atrs = out[f"ATR_{atr_period}"].to_numpy(dtype=np.float64)
    dates = out.index.to_numpy()

    n = len(out)
    labels = np.full(n, np.nan)
    entry_prices = np.full(n, np.nan)
    exit_prices = np.full(n, np.nan)
    upper_barriers = np.full(n, np.nan)
    lower_barriers = np.full(n, np.nan)
    days_held = np.full(n, np.nan)
    realized_returns = np.full(n, np.nan)
    exit_dates = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")

    for i in range(n):
        atr_val = atrs[i]
        start_offset = 1
        end_idx = i + max_days
        if np.isnan(atr_val) or atr_val <= 0 or end_idx >= n:
            continue

        entry_idx = i + 1 if use_next_open else i
        entry = opens[entry_idx] if use_next_open else closes[entry_idx]
        if np.isnan(entry) or entry <= 0:
            continue

        tp_price = entry + tp_mult * atr_val
        sl_price = entry - sl_mult * atr_val

        entry_prices[i] = entry
        upper_barriers[i] = tp_price
        lower_barriers[i] = sl_price

        # Monitor forward bars inside the 3-to-10-day swing window
        hit_label = 0
        exit_idx = end_idx
        exit_px = closes[end_idx]

        for j in range(i + start_offset, end_idx + 1):
            hold_days = j - i
            hit_sl = lows[j] <= sl_price
            hit_tp = highs[j] >= tp_price

            # Conservative tie-break: assume stop-loss hit first if both trigger same day
            if hit_sl and hit_tp:
                hit_label = -1
                exit_idx = j
                exit_px = sl_price
                break
            elif hit_sl:
                hit_label = -1
                exit_idx = j
                exit_px = sl_price
                break
            elif hit_tp and hold_days >= min_days:
                hit_label = 1
                exit_idx = j
                exit_px = tp_price
                break

        labels[i] = hit_label
        exit_prices[i] = exit_px
        days_held[i] = exit_idx - i
        realized_returns[i] = (exit_px - entry) / entry
        exit_dates[i] = dates[exit_idx]

    out["Entry_Price"] = entry_prices
    out["Exit_Price"] = exit_prices
    out["Upper_Barrier"] = upper_barriers
    out["Lower_Barrier"] = lower_barriers
    out["Days_Held"] = days_held
    out["Realized_Return"] = realized_returns
    out["Exit_Date"] = exit_dates
    out["Label"] = labels
    return out


def run_labeling_pipeline(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    atr_period: int = 14,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    min_days: int = 3,
    max_days: int = 10,
) -> pd.DataFrame:
    """Process all Parquet/CSV files in raw_dir and save combined labeled data."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        list(raw_dir.glob("*.parquet")) + list(raw_dir.glob("*.csv"))
    )
    if not files:
        raise FileNotFoundError(f"No .parquet or .csv files found in {raw_dir}")

    all_frames: list[pd.DataFrame] = []
    for file_path in files:
        ticker = file_path.stem.upper()
        df = load_ohlcv(file_path)
        labeled = apply_triple_barrier(
            df=df,
            ticker=ticker,
            atr_period=atr_period,
            tp_mult=tp_mult,
            sl_mult=sl_mult,
            min_days=min_days,
            max_days=max_days,
        )
        all_frames.append(labeled)

        # Save per-ticker processed file
        ticker_out = processed_dir / f"{ticker}_labeled.parquet"
        labeled.to_parquet(ticker_out)

    combined = pd.concat(all_frames, axis=0)
    if combined.index.name in combined.columns:
        combined = combined.drop(columns=[combined.index.name])
    combined = combined.reset_index()

    combined_out = processed_dir / "swing_labeled_all.parquet"
    combined.to_parquet(combined_out, index=False)

    # Print quick class-balance summary
    valid = combined.dropna(subset=["Label"])
    counts = valid["Label"].value_counts().sort_index()
    pcts = (valid["Label"].value_counts(normalize=True).sort_index() * 100).round(2)

    print(f"\nSaved {len(files)} ticker files + combined dataset -> {combined_out}")
    print(f"Total labeled rows: {len(valid):,}")
    for lbl in [-1.0, 0.0, 1.0]:
        c = counts.get(lbl, 0)
        p = pcts.get(lbl, 0.0)
        name = {-1.0: "Stop (-1)", 0.0: "Timeout (0)", 1.0: "Target (+1)"}[lbl]
        print(f"  {name:<12}: {c:>7,}  ({p:>5.2f}%)")

    return combined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute ATR triple-barrier swing labels.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--atr-period", type=int, default=14)
    parser.add_argument("--tp-mult", type=float, default=2.0)
    parser.add_argument("--sl-mult", type=float, default=1.0)
    parser.add_argument("--min-days", type=int, default=3)
    parser.add_argument("--max-days", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_labeling_pipeline(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        atr_period=args.atr_period,
        tp_mult=args.tp_mult,
        sl_mult=args.sl_mult,
        min_days=args.min_days,
        max_days=args.max_days,
    )