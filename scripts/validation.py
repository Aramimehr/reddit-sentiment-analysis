import pandas as pd

import settings

settings.VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

validation_path = settings.VALIDATION_FILE

if validation_path.exists():
    raise SystemExit(
        "Validation file already exists. Back it up or move it before resampling."
    )

df = pd.read_csv(settings.PROCESSED_FILE)

sample = df.sample(
    n=min(settings.VALIDATION_SIZE, len(df)), random_state=settings.RANDOM_SEED
)

sample = sample[["id", "body"]].copy()

sample["human_label"] = ""

sample.to_csv(validation_path, index=False)

print("Validation sample created!")
