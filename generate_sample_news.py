"""
generate_sample_news.py
------------------------
One-time helper script used to build the bundled sample dataset
(data/financial_news_sample.csv).

You do NOT need to run this to use the project — the CSV is already
included. This script is here purely so it's clear where the sample
data came from and so you can regenerate / extend it if you want.

Ticker used: AAPL (Apple Inc.)
"""

import pandas as pd
import numpy as np

np.random.seed(42)

TICKER = "AAPL"

# Hand-written headline templates, grouped by the sentiment they are
# meant to carry. Kept simple and realistic (business-news style).
BULLISH_HEADLINES = [
    "Apple shares surge after strong quarterly earnings beat",
    "Apple stock jumps on record iPhone sales in holiday quarter",
    "Analysts raise Apple price target on robust demand",
    "Apple announces bigger-than-expected share buyback program",
    "Apple services revenue hits all-time high, boosting outlook",
    "Wall Street bullish on Apple after strong guidance",
    "Apple stock rallies as supply chain concerns ease",
    "Apple gains as new product launch exceeds expectations",
    "Investors optimistic as Apple margins expand",
    "Apple upgraded to 'buy' by major brokerage",
    "Apple stock climbs on positive holiday sales data",
    "Apple beats revenue estimates, shares pop in after-hours trade",
    "Strong iPhone upgrade cycle lifts Apple shares",
    "Apple stock hits new high on AI feature rollout optimism",
    "Apple reports better-than-expected China sales, stock rises",
]

BEARISH_HEADLINES = [
    "Apple shares fall after disappointing iPhone sales report",
    "Apple stock drops on weak quarterly guidance",
    "Analysts cut Apple price target citing demand concerns",
    "Apple faces backlash over pricing, shares slide",
    "Apple stock declines amid supply chain disruption fears",
    "Wall Street turns cautious on Apple after soft China data",
    "Apple shares tumble on regulatory scrutiny in EU",
    "Apple stock slips as antitrust lawsuit weighs on sentiment",
    "Investors worried as Apple services growth slows",
    "Apple downgraded to 'hold' amid weakening demand",
    "Apple stock falls on reports of production cuts",
    "Apple misses revenue estimates, shares drop in after-hours trade",
    "Weak iPhone upgrade cycle drags Apple shares lower",
    "Apple stock slides on chip supply shortage concerns",
    "Apple reports disappointing China sales, stock under pressure",
]

NEUTRAL_HEADLINES = [
    "Apple to hold annual shareholder meeting next month",
    "Apple announces date for next product event",
    "Apple releases minor software update for iPhone users",
    "Apple executive to speak at industry conference",
    "Apple files routine patent application for new accessory",
    "Apple opens new retail store in downtown location",
    "Apple publishes annual environmental impact report",
    "Apple confirms leadership team unchanged for coming year",
    "Apple stock trades flat ahead of earnings report",
    "Apple to report quarterly results next week",
    "Apple maintains current dividend payout schedule",
    "Apple partners with local university on research program",
    "Apple stock little changed in quiet trading session",
    "Apple updates developer guidelines for App Store",
    "Apple to participate in upcoming tech trade show",
]

# Business days over a ~4 month window
dates = pd.bdate_range(start="2025-01-02", end="2025-04-30")

rows = []
for d in dates:
    n_headlines = np.random.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.2, 0.1])
    # Give each day a "mood" so sentiment isn't pure random noise —
    # this makes the sentiment vs. price relationship learnable.
    mood = np.random.choice(["bullish", "bearish", "neutral"], p=[0.35, 0.35, 0.3])

    if mood == "bullish":
        pool_weights = [0.65, 0.15, 0.20]
    elif mood == "bearish":
        pool_weights = [0.15, 0.65, 0.20]
    else:
        pool_weights = [0.30, 0.30, 0.40]

    for _ in range(n_headlines):
        pool = np.random.choice(["bull", "bear", "neutral"], p=pool_weights)
        if pool == "bull":
            headline = np.random.choice(BULLISH_HEADLINES)
        elif pool == "bear":
            headline = np.random.choice(BEARISH_HEADLINES)
        else:
            headline = np.random.choice(NEUTRAL_HEADLINES)

        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "ticker": TICKER,
            "headline": headline,
        })

news_df = pd.DataFrame(rows)
news_df.to_csv("data/financial_news_sample.csv", index=False)
print(f"Wrote {len(news_df)} headlines to data/financial_news_sample.csv")
