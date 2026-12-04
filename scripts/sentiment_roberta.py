import pandas as pd
from tqdm import tqdm
from transformers import pipeline

import settings

settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(settings.PROCESSED_FILE)

classifier = pipeline(
    "sentiment-analysis", model=settings.ROBERTA_MODEL, device=settings.DEVICE
)

texts = df["body"].tolist()

results = []

batch_size = settings.BATCH_SIZE

for i in tqdm(range(0, len(texts), batch_size), desc="Sentiment Analysis"):
    batch = texts[i : i + batch_size]

    batch_results = classifier(
        batch, truncation=True, max_length=settings.MAX_LENGTH, batch_size=batch_size
    )

    results.extend(batch_results)


df["sentiment"] = [result["label"].lower() for result in results]

df["confidence"] = [result["score"] for result in results]

print(df["sentiment"].value_counts())

df.to_csv(settings.ROBERTA_FILE, index=False)

print("Sentiment analysis completed!")
