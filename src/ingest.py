from pathlib import Path
import yaml
import pandas as pd
import yfinance as yf


def load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_ticker_history(
    ticker: str,
    start_date: str,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download daily OHLCV history for a single ticker and standardize columns."""
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )

    if df.empty:
        raise ValueError(f"No data returned for ticker: {ticker}")

    # Flatten MultiIndex columns if yfinance returns (Price, Ticker) tuples
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.reset_index()
    df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
    df["ticker"] = ticker

    expected_cols = ["date", "ticker", "open", "high", "low", "close", "volume"]
    df = df[expected_cols].sort_values("date").drop_duplicates(subset=["date"])
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)

    return df.reset_index(drop=True)


def run_ingestion(config_path: str = "config/config.yaml") -> None:
    cfg = load_config(config_path)
    raw_dir = Path(cfg["data"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    start_date = cfg["data"]["start_date"]
    end_date = cfg["data"]["end_date"]

    all_symbols = list(
        dict.fromkeys(cfg["universe"]["tickers"] + cfg["universe"]["benchmarks"])
    )

    print(f"Starting daily ingestion for {len(all_symbols)} symbols...")
    for symbol in all_symbols:
        safe_name = symbol.replace("^", "INDEX_")
        out_path = raw_dir / f"{safe_name}.parquet"
        try:
            df = fetch_ticker_history(symbol, start_date=start_date, end_date=end_date)
            df.to_parquet(out_path, index=False)
            print(
                f"  [OK] {symbol:<8} -> {len(df):>5} rows "
                f"({df['date'].min().date()} to {df['date'].max().date()})"
            )
        except Exception as exc:
            print(f"  [ERR] {symbol:<8} -> {exc}")


if __name__ == "__main__":
    run_ingestion()