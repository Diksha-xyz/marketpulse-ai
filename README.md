# Market Sentiment & Price Movement Analysis

A beginner-level project that combines **financial news sentiment analysis**
with **historical stock price data** to explore — and predict — short-term
next-day price direction (Bullish / Bearish).

Built for a Futures First-style internship application, where the role
involves analyzing financial news and data to gauge market sentiment.

---

## What it does

1. **Sentiment analysis** — Runs VADER sentiment analysis on a CSV of
   financial news headlines and classifies each one as **Bullish**,
   **Neutral**, or **Bearish**.
2. **Price data** — Downloads historical daily price data for a stock
   (default: AAPL) using `yfinance`.
3. **Technical indicators** — Computes daily return, a 5-day Simple
   Moving Average (SMA), and 14-day RSI.
4. **Merge** — Aggregates headline-level sentiment into a daily score
   and merges it with the price/indicator data.
5. **Modeling** — Trains a **Logistic Regression** model to predict
   whether the stock will close **up** or **down/flat** the next
   trading day, using price indicators + sentiment as features.
6. **Evaluation** — Reports accuracy, precision, recall, F1-score, and
   a confusion matrix.
7. **Dashboard** — A simple **Streamlit** app that visualizes price,
   sentiment, news volume, and the model's next-day prediction.

---

## Project structure

```
market_sentiment_project/
├── data/
│   └── financial_news_sample.csv   # sample news dataset (included)
├── outputs/                        # created automatically (confusion matrix plot, etc.)
├── generate_sample_news.py         # (optional) script used to build the sample CSV
├── sentiment_analysis.py           # Step 1: headline sentiment (VADER)
├── data_pipeline.py                # Step 2: price data + indicators + merge
├── model.py                        # Step 3: Logistic Regression + evaluation
├── app.py                          # Step 4: Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

> **Note:** `yfinance` needs an internet connection to download price
> data. If you're offline, you can skip the live download and use any
> saved CSV of price data with the same column names as a substitute —
> see `data_pipeline.py`.

---

## Run instructions

Run the pipeline step by step from the project folder:

```bash
# Step 1 — score the sample news headlines with VADER
python sentiment_analysis.py
# -> creates data/news_with_sentiment.csv and data/daily_sentiment.csv

# Step 2 — download price data, compute indicators, merge with sentiment
python data_pipeline.py
# -> creates data/merged_dataset.csv

# Step 3 — train & evaluate the Logistic Regression model
python model.py
# -> prints accuracy / precision / recall / F1
# -> saves outputs/confusion_matrix.png

# Step 4 — launch the interactive dashboard
streamlit run app.py
```

The Streamlit app also has a **"Rebuild data"** button in the sidebar
that reruns the whole pipeline (steps 1–3) in the background, so once
your environment is set up you can just run `streamlit run app.py`
directly.

---

## Dataset

`data/financial_news_sample.csv` contains ~160 sample financial news
headlines about **AAPL** spanning Jan–Apr 2025, hand-written to be
realistic (bullish, bearish, and neutral business-news style
headlines). Columns:

| column   | description                          |
|----------|---------------------------------------|
| date     | headline date (YYYY-MM-DD)            |
| ticker   | stock ticker the headline relates to  |
| headline | the news headline text                |

You can replace this file with a real news dataset (e.g. exported from
a news API or Kaggle financial-news dataset) as long as it has the
same three columns.

---

## How the model works (kept intentionally simple)

- **Features:** daily return, 5-day SMA, 14-day RSI, average daily
  sentiment score, news count, bullish headline count, bearish
  headline count.
- **Target:** `1` if next day's close is higher than today's close,
  else `0`.
- **Split:** chronological 80/20 train/test split (not shuffled),
  since this is time-series data and shuffling would leak future
  information into training.
- **Model:** `LogisticRegression` from scikit-learn, with features
  standardized using `StandardScaler`.
- **Evaluation:** accuracy, precision, recall, F1-score, and a
  confusion matrix on the held-out test period.

This is deliberately simple — no deep learning, no FinBERT, no
backtesting engine — so every design choice can be explained clearly
in an interview.

---

## Possible extensions (not implemented, for discussion)

- Add more tickers / sector-level sentiment.
- Try additional models (Random Forest, XGBoost) and compare.
- Use a rolling/walk-forward validation instead of a single split.
- Pull live news via a news API instead of a static CSV.

---

## Resume-ready bullets

- Built an end-to-end **Market Sentiment & Price Movement Analysis**
  pipeline in Python, combining VADER-based NLP sentiment scoring of
  financial news headlines with historical stock data via yFinance.
- Engineered technical indicators (daily return, SMA, RSI) and merged
  them with daily aggregated news sentiment to create a supervised
  learning dataset for next-day price direction prediction.
- Trained and evaluated a **Logistic Regression** classifier
  (accuracy, precision, recall, F1-score, confusion matrix) and built
  an interactive **Streamlit dashboard** to visualize price,
  sentiment trends, and live model predictions.
