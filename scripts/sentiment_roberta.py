import pandas as pd
from tqdm import tqdm
from transformers import pipeline

from settings import PROCESSED_DIR

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PROCESSED_DIR / "processed_london.csv")

classifier = pipeline(
    "sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

texts = df["body"].tolist()

results = []

batch_size = 8

for i in tqdm(range(0, len(texts), batch_size), desc="Sentiment Analysis"):
    batch = texts[i : i + batch_size]

    batch_results = classifier(
        batch, truncation=True, max_length=512, batch_size=batch_size
    )

    results.extend(batch_results)


df["sentiment"] = [result["label"].lower() for result in results]

df["confidence"] = [result["score"] for result in results]

print(df["sentiment"].value_counts())

df.to_csv(PROCESSED_DIR / "sentiment_roberta_london.csv", index=False)

print("Sentiment analysis completed!")
