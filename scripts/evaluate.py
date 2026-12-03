import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
)

from settings import EVALUATION_FIGURES_DIR, PROCESSED_DIR, VALIDATION_DIR

EVALUATION_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PROCESSED_DIR / "sentiment_london.csv")

validation = pd.read_csv(VALIDATION_DIR / "validation.csv")

validation = validation.merge(df[["id", "sentiment"]], on="id")

labels = ["negative", "neutral", "positive"]

validation = validation[validation["human_label"].isin(labels)]

y_true = validation["human_label"]
y_pred = validation["sentiment"]

print("Evaluated comments:", len(validation))

print("Accuracy:", accuracy_score(y_true, y_pred))

print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

ConfusionMatrixDisplay.from_predictions(y_true, y_pred, labels=labels, cmap="Blues")

plt.title("VADER Confusion Matrix")
plt.tight_layout()
plt.savefig(EVALUATION_FIGURES_DIR / "confusion_matrix.png", dpi=150)
plt.close()
