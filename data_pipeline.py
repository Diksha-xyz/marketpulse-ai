"""
data_pipeline.py
------------------
Downloads historical price data with yFinance, computes a few basic
technical indicators, and merges the result with the daily sentiment
data produced by sentiment_analysis.py.

Usage:
    python sentiment_analysis.py     # must run first (creates data/daily_sentiment.csv)
    python data_pipeline.py          # creates data/merged_dataset.csv
"""

import pandas as pd
import yfinance as yf

TICKER = "AAPL"
START_DATE = "2025-01-01"
END_DATE = "2025-05-15"   # a little past the last news date, so we can
                          # compute "next-day" return for the last day too

SMA_WINDOW = 5
RSI_WINDOW = 14


def download_price_data(ticker: str = TICKER, start: str = START_DATE, end: str = END_DATE) -> pd.DataFrame:
    """Download daily OHLCV data from Yahoo Finance."""
    price_df = yf.download(ticker, start=start, end=end, progress=False)

    # yfinance sometimes returns MultiIndex columns (ticker, field) —
    # flatten to simple column names.
    if isinstance(price_df.columns, pd.MultiIndex):
        price_df.columns = price_df.columns.get_level_values(0)

    price_df = price_df.reset_index()
    price_df = price_df.rename(columns={"Date": "date", "Close": "close"})
    price_df["date"] = pd.to_datetime(price_df["date"])
    return price_df[["date", "Open", "High", "Low", "close", "Volume"]]


def compute_indicators(price_df: pd.DataFrame) -> pd.DataFrame:
    """Add daily return, simple moving average (SMA) and RSI columns."""
    df = price_df.copy().sort_values("date").reset_index(drop=True)

    # Daily return (%)
    df["daily_return"] = df["close"].pct_change() * 100

    # Simple Moving Average
    df[f"sma_{SMA_WINDOW}"] = df["close"].rolling(window=SMA_WINDOW).mean()

    # RSI (Relative Strength Index) — classic 14-day formula
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=RSI_WINDOW).mean()
    avg_loss = loss.rolling(window=RSI_WINDOW).mean()
    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # Target label: did the price go UP the next trading day?
    # 1 = next day close > today's close (Bullish), 0 = otherwise (Bearish/flat)
    df["next_day_return"] = df["daily_return"].shift(-1)
    df["next_day_close"] = df["close"].shift(-1)
    df["target_up"] = (df["next_day_close"] > df["close"]).astype(int)

    return df


def merge_with_sentiment(price_with_indicators: pd.DataFrame, daily_sentiment: pd.DataFrame) -> pd.DataFrame:
    """Left-join price/indicator data with daily sentiment on date.
    Days with no news get 0 news_count and neutral (0) sentiment score."""
    merged = pd.merge(price_with_indicators, daily_sentiment, on="date", how="left")

    merged["news_count"] = merged["news_count"].fillna(0)
    merged["avg_sentiment_score"] = merged["avg_sentiment_score"].fillna(0)
    merged["bullish_count"] = merged["bullish_count"].fillna(0)
    merged["bearish_count"] = merged["bearish_count"].fillna(0)
    merged["neutral_count"] = merged["neutral_count"].fillna(0)
    merged["daily_sentiment"] = merged["daily_sentiment"].fillna("Neutral")

    return merged


if __name__ == "__main__":
    print(f"Downloading {TICKER} price data from {START_DATE} to {END_DATE}...")
    prices = download_price_data()
    prices_with_indicators = compute_indicators(prices)

    daily_sentiment = pd.read_csv("data/daily_sentiment.csv", parse_dates=["date"])

    merged = merge_with_sentiment(prices_with_indicators, daily_sentiment)
    merged.to_csv("data/merged_dataset.csv", index=False)

    print(f"Saved merged dataset with {len(merged)} rows to data/merged_dataset.csv")
    print(merged[["date", "close", "daily_return", f"sma_{SMA_WINDOW}", "rsi_14",
                   "avg_sentiment_score", "news_count", "target_up"]].tail(10))
