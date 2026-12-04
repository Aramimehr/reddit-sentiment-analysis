import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from transformers import pipeline

import settings

settings.EVALUATION_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
settings.VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(settings.VALIDATION_FILE)

labels = settings.LABELS

df = df[df["human_label"].isin(labels)].copy()

if df.empty:
    raise SystemExit("No usable reference labels. Annotate validation.csv first.")


classifier = pipeline(
    "sentiment-analysis", model=settings.ROBERTA_MODEL, device=settings.DEVICE
)


results = classifier(
    df["body"].tolist(),
    truncation=True,
    max_length=settings.MAX_LENGTH,
    batch_size=settings.BATCH_SIZE,
)


df["prediction"] = [result["label"].lower() for result in results]

df["confidence"] = [result["score"] for result in results]


y_true = df["human_label"]
y_pred = df["prediction"]


print("Evaluated comments:", len(df))

print("Accuracy:", accuracy_score(y_true, y_pred))

print(classification_report(y_true, y_pred, labels=labels, zero_division=0))


ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, cmap="Blues")

plt.title("RoBERTa Confusion Matrix")
plt.tight_layout()
plt.savefig(settings.ROBERTA_CONFUSION_FIGURE, dpi=settings.FIGURE_DPI)
plt.close()


df.to_csv(settings.ROBERTA_VALIDATION_FILE, index=False)
