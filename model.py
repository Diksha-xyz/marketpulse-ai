"""
model.py
---------
Trains a simple Logistic Regression model to predict whether the stock
will close UP (1) or DOWN/flat (0) the next trading day, using price
indicators + news sentiment as features.

Usage:
    python model.py
    (reads data/merged_dataset.csv, prints evaluation metrics,
     saves a confusion matrix plot to outputs/confusion_matrix.png)
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

FEATURE_COLUMNS = [
    "daily_return",
    "sma_5",
    "rsi_14",
    "avg_sentiment_score",
    "news_count",
    "bullish_count",
    "bearish_count",
]
TARGET_COLUMN = "target_up"


def load_model_data(path: str = "data/merged_dataset.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    # Drop rows with missing indicator values (start of the RSI/SMA windows)
    # and the very last row (no "next day" to predict for it).
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    return df


def train_and_evaluate(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    # Chronological split (not shuffled) — more realistic for time series:
    # train on the earlier part of history, test on the more recent part.
    split_index = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }

    print("=== Evaluation Metrics (holdout test set) ===")
    for name, value in metrics.items():
        print(f"{name.capitalize():10s}: {value:.3f}")

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["Down/Flat", "Up"], zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    print("=== Confusion Matrix ===")
    print(cm)

    os.makedirs("outputs", exist_ok=True)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Down/Flat", "Up"])
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix — Next-Day Price Direction")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png")
    print("\nSaved confusion matrix plot to outputs/confusion_matrix.png")

    return model, scaler, metrics


if __name__ == "__main__":
    data = load_model_data()
    print(f"Loaded {len(data)} rows with complete features.\n")
    train_and_evaluate(data)
