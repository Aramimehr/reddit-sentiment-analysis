import pandas as pd

from settings import PROCESSED_DIR, VALIDATION_DIR

VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

validation_path = VALIDATION_DIR / "validation.csv"

if validation_path.exists():
    raise SystemExit(
        "Validation file already exists. Back it up or move it before resampling."
    )

df = pd.read_csv(PROCESSED_DIR / "sentiment_london.csv")

sample = df.sample(n=min(100, len(df)), random_state=42)

sample = sample[["id", "body"]].copy()

sample["human_label"] = ""

sample.to_csv(validation_path, index=False)

print("Validation sample created!")
