import matplotlib.pyplot as plt
import pandas as pd

import settings

settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
settings.EDA_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load dataset

df = pd.read_json(settings.RAW_FILE, lines=True)

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())


# 2. Clean dataset

initial_count = len(df)

df = df.drop_duplicates(subset="id")

df = df.dropna(subset=["body", "created_utc"])

df["body"] = df["body"].str.strip()

df = df[~df["body"].isin(["[deleted]", "[removed]", ""])]

print(f"\nOriginal comments: {initial_count}")
print(f"Valid comments: {len(df)}")
print(f"Removed comments: {initial_count - len(df)}")


# 3. Extract time features

df["datetime"] = pd.to_datetime(df["created_utc"], unit="s", utc=True)

df["datetime"] = df["datetime"].dt.tz_convert(settings.TIMEZONE)

df["hour"] = df["datetime"].dt.hour
df["day"] = df["datetime"].dt.day_name()
df["date"] = df["datetime"].dt.date

df["is_weekend"] = df["datetime"].dt.dayofweek >= 5


# 4. Extract text features

df["length"] = df["body"].str.len()
df["word_count"] = df["body"].str.split().str.len()

print("\nProcessed dataset:")
print(df.head())


# 5. Number of comments by hour

hourly_counts = df.groupby("hour").size().reindex(range(24), fill_value=0)

print("\nHourly comment counts:")
print(hourly_counts)

plt.figure(figsize=settings.HOURLY_FIGURE_SIZE)

plt.bar(hourly_counts.index, hourly_counts.values)

plt.title("Reddit Comments by Hour")
plt.xlabel(f"Hour of Day ({settings.TIMEZONE})")
plt.ylabel("Number of Comments")
plt.xticks(range(24))
plt.grid(axis="y", alpha=0.2)

plt.tight_layout()
plt.savefig(settings.HOURLY_COMMENTS_FIGURE, dpi=settings.FIGURE_DPI)
plt.close()


# 6. Average word count by hour

hourly_words = df.groupby("hour")["word_count"].mean().reindex(range(24))

print("\nAverage word count by hour:")
print(hourly_words)

plt.figure(figsize=settings.HOURLY_FIGURE_SIZE)

plt.plot(hourly_words.index, hourly_words.values, marker="o")

plt.title("Average Comment Word Count by Hour")
plt.xlabel(f"Hour of Day ({settings.TIMEZONE})")
plt.ylabel("Average Word Count")
plt.xticks(range(24))
plt.grid(alpha=0.2)

plt.tight_layout()
plt.savefig(settings.HOURLY_WORD_COUNT_FIGURE, dpi=settings.FIGURE_DPI)
plt.close()


# 7. Save processed dataset

df.to_csv(settings.PROCESSED_FILE, index=False)

print("\nAnalysis completed!")
