"""
sentiment_analysis.py
----------------------
Runs VADER sentiment analysis on a CSV of financial news headlines and
classifies each headline as Bullish / Neutral / Bearish.

VADER (Valence Aware Dictionary and sEntiment Reasoner) is a simple,
rule-based sentiment tool that works well on short text like headlines
and social-media posts, which is why it's a common beginner-friendly
choice for financial-news sentiment projects.

Usage:
    python sentiment_analysis.py
    (reads data/financial_news_sample.csv, writes data/news_with_sentiment.csv)
"""

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Thresholds recommended by the VADER documentation for classifying
# the compound score into positive / neutral / negative.
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05


def classify_score(compound_score: float) -> str:
    """Map a VADER compound score to a market-sentiment label."""
    if compound_score >= POSITIVE_THRESHOLD:
        return "Bullish"
    elif compound_score <= NEGATIVE_THRESHOLD:
        return "Bearish"
    else:
        return "Neutral"


def add_sentiment_columns(news_df: pd.DataFrame, text_col: str = "headline") -> pd.DataFrame:
    """
    Given a DataFrame with a headline/text column, add:
      - compound_score : raw VADER compound sentiment score (-1 to 1)
      - sentiment      : Bullish / Neutral / Bearish label
    """
    analyzer = SentimentIntensityAnalyzer()

    scores = news_df[text_col].astype(str).apply(analyzer.polarity_scores)
    news_df = news_df.copy()
    news_df["compound_score"] = scores.apply(lambda s: s["compound"])
    news_df["sentiment"] = news_df["compound_score"].apply(classify_score)
    return news_df


def build_daily_sentiment(news_with_sentiment: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate headline-level sentiment into one row per day:
      - avg_sentiment_score : mean compound score for the day
      - news_count          : number of headlines that day
      - bullish_count / bearish_count / neutral_count
      - daily_sentiment     : Bullish/Neutral/Bearish label for the day
                              (based on the average compound score)
    """
    daily = (
        news_with_sentiment
        .groupby("date")
        .agg(
            avg_sentiment_score=("compound_score", "mean"),
            news_count=("headline", "count"),
            bullish_count=("sentiment", lambda s: (s == "Bullish").sum()),
            bearish_count=("sentiment", lambda s: (s == "Bearish").sum()),
            neutral_count=("sentiment", lambda s: (s == "Neutral").sum()),
        )
        .reset_index()
    )
    daily["daily_sentiment"] = daily["avg_sentiment_score"].apply(classify_score)
    daily["date"] = pd.to_datetime(daily["date"])
    return daily


if __name__ == "__main__":
    news = pd.read_csv("data/financial_news_sample.csv")
    news_scored = add_sentiment_columns(news)
    news_scored.to_csv("data/news_with_sentiment.csv", index=False)
    print("Saved headline-level sentiment to data/news_with_sentiment.csv")
    print(news_scored[["date", "headline", "compound_score", "sentiment"]].head(10))

    daily_sentiment = build_daily_sentiment(news_scored)
    daily_sentiment.to_csv("data/daily_sentiment.csv", index=False)
    print("\nSaved daily aggregated sentiment to data/daily_sentiment.csv")
    print(daily_sentiment.head(10))
