import matplotlib.pyplot as plt
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from settings import PROCESSED_DIR, VADER_FIGURES_DIR

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
VADER_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load processed data

df = pd.read_csv(PROCESSED_DIR / "processed_london.csv")

analyzer = SentimentIntensityAnalyzer()


# 2. Calculate sentiment score


def get_sentiment_score(text):
    return analyzer.polarity_scores(text)["compound"]


df["sentiment_score"] = df["body"].apply(get_sentiment_score)


# 3. Classify sentiment


def classify_sentiment(score):
    if score >= 0.05:
        return "positive"

    elif score <= -0.05:
        return "negative"

    return "neutral"


df["sentiment"] = df["sentiment_score"].apply(classify_sentiment)

print(df[["body", "hour", "sentiment_score", "sentiment"]].head())

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())


# 4. Average sentiment by hour

hourly_sentiment = df.groupby("hour")["sentiment_score"].mean().reindex(range(24))

plt.figure(figsize=(12, 5))

plt.plot(hourly_sentiment.index, hourly_sentiment.values, marker="o")

plt.axhline(0, color="gray", linestyle="--")

plt.title("Average Sentiment by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Sentiment Score")
plt.xticks(range(24))
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(VADER_FIGURES_DIR / "hourly_sentiment.png", dpi=150)
plt.close()


# 5. Percentage of negative comments by hour

df["is_negative"] = df["sentiment"] == "negative"

hourly_negative = df.groupby("hour")["is_negative"].mean().reindex(range(24)) * 100

plt.figure(figsize=(12, 5))

plt.bar(hourly_negative.index, hourly_negative.values)

plt.title("Negative Comments by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Negative Comments (%)")
plt.xticks(range(24))
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(VADER_FIGURES_DIR / "hourly_negative.png", dpi=150)
plt.close()


# 6. Save results

df.to_csv(PROCESSED_DIR / "sentiment_london.csv", index=False)

print("\nSentiment analysis completed!")
