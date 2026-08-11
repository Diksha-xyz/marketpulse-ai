"""
app.py
-------
Simple Streamlit dashboard that ties the whole project together:
  - Price chart with SMA overlay
  - Daily sentiment score chart
  - News count per day
  - Logistic Regression prediction for the next trading day

Run with:
    streamlit run app.py

Note: this app expects data/merged_dataset.csv to already exist.
Run sentiment_analysis.py then data_pipeline.py first (see README),
or just click the "Rebuild data" button in the sidebar.
"""

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sentiment_analysis import add_sentiment_columns, build_daily_sentiment
from data_pipeline import download_price_data, compute_indicators, merge_with_sentiment
from model import FEATURE_COLUMNS, TARGET_COLUMN, load_model_data, train_and_evaluate

st.set_page_config(page_title="Market Sentiment & Price Movement", layout="wide")

st.title("📈 Market Sentiment & Price Movement Analysis")
st.caption("Financial news sentiment (VADER) combined with price indicators to predict next-day direction.")


@st.cache_data
def build_dataset():
    news = pd.read_csv("data/financial_news_sample.csv")
    news_scored = add_sentiment_columns(news)
    daily_sentiment = build_daily_sentiment(news_scored)

    prices = download_price_data()
    prices_with_indicators = compute_indicators(prices)

    merged = merge_with_sentiment(prices_with_indicators, daily_sentiment)
    return news_scored, daily_sentiment, merged


# --- Sidebar ---
st.sidebar.header("Controls")
if st.sidebar.button("🔄 Rebuild data (news → sentiment → price → merge)"):
    st.cache_data.clear()

try:
    news_scored, daily_sentiment, merged = build_dataset()
except Exception as e:
    st.error(
        "Couldn't build the dataset. Make sure you have an internet connection "
        f"(needed for yfinance) and the required packages installed.\n\nError: {e}"
    )
    st.stop()

merged = merged.sort_values("date")

# --- Top row: key numbers ---
col1, col2, col3, col4 = st.columns(4)
latest = merged.dropna(subset=["close"]).iloc[-1]
col1.metric("Latest Close", f"${latest['close']:.2f}")
col2.metric("Latest Daily Return", f"{latest['daily_return']:.2f}%")
col3.metric("Total News Headlines", int(news_scored.shape[0]))
col4.metric("Latest Sentiment", latest["daily_sentiment"] if pd.notna(latest["daily_sentiment"]) else "Neutral")

st.divider()

# --- Price chart with SMA ---
st.subheader("Price & 5-Day SMA")
fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(merged["date"], merged["close"], label="Close Price")
ax1.plot(merged["date"], merged["sma_5"], label="5-Day SMA", linestyle="--")
ax1.set_xlabel("Date")
ax1.set_ylabel("Price ($)")
ax1.legend()
st.pyplot(fig1)

# --- Sentiment chart ---
st.subheader("Daily Average Sentiment Score")
fig2, ax2 = plt.subplots(figsize=(10, 3))
colors = merged["avg_sentiment_score"].apply(lambda s: "green" if s > 0 else ("red" if s < 0 else "gray"))
ax2.bar(merged["date"], merged["avg_sentiment_score"], color=colors)
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_ylabel("Avg. Compound Score")
st.pyplot(fig2)

# --- News count chart ---
st.subheader("Daily News Headline Count")
fig3, ax3 = plt.subplots(figsize=(10, 3))
ax3.bar(merged["date"], merged["news_count"], color="steelblue")
ax3.set_ylabel("Number of Headlines")
st.pyplot(fig3)

st.divider()

# --- Model prediction section ---
st.subheader("🔮 Next-Day Movement Prediction (Logistic Regression)")

data = load_model_data()
if len(data) < 20:
    st.warning("Not enough historical rows yet to train a reliable model. Try a longer date range.")
else:
    model, scaler, metrics = train_and_evaluate(data)

    mcol1, mcol2, mcol3, mcol4 = st.columns(4)
    mcol1.metric("Accuracy", f"{metrics['accuracy']:.2f}")
    mcol2.metric("Precision", f"{metrics['precision']:.2f}")
    mcol3.metric("Recall", f"{metrics['recall']:.2f}")
    mcol4.metric("F1 Score", f"{metrics['f1_score']:.2f}")

    st.image("outputs/confusion_matrix.png", caption="Confusion Matrix (holdout test set)", width=400)

    # Predict for the most recent complete row
    latest_features = data[FEATURE_COLUMNS].iloc[[-1]]
    latest_scaled = scaler.transform(latest_features)
    prediction = model.predict(latest_scaled)[0]
    probability = model.predict_proba(latest_scaled)[0][1]

    label = "📈 Bullish (price expected UP)" if prediction == 1 else "📉 Bearish (price expected DOWN/flat)"
    st.success(f"Prediction for the next trading day: **{label}**  \nModel confidence (probability of UP): {probability:.1%}")

st.divider()
st.subheader("Recent Headlines")
st.dataframe(
    news_scored[["date", "headline", "sentiment", "compound_score"]]
    .sort_values("date", ascending=False)
    .head(20),
    use_container_width=True,
)
