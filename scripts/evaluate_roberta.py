import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)
from transformers import pipeline

from settings import EVALUATION_FIGURES_DIR, VALIDATION_DIR

EVALUATION_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(VALIDATION_DIR / "validation.csv")

labels = ["negative", "neutral", "positive"]

df = df[df["human_label"].isin(labels)].copy()


classifier = pipeline(
    "sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)


results = classifier(df["body"].tolist(), truncation=True, max_length=512, batch_size=8)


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
plt.savefig(EVALUATION_FIGURES_DIR / "roberta_confusion_matrix.png", dpi=150)
plt.close()


df.to_csv(VALIDATION_DIR / "roberta_validation.csv", index=False)
