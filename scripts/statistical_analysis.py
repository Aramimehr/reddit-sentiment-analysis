import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import chi2_contingency

import settings

settings.STATISTICS_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
settings.TABLES_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load dataset

df = pd.read_csv(settings.ROBERTA_FILE)


# 2. Create negative sentiment feature

df["is_negative"] = df["sentiment"] == "negative"


# 3. Calculate hourly statistics

hourly_stats = df.groupby("hour").agg(
    total_comments=("sentiment", "count"),
    negative_comments=("is_negative", "sum"),
    negative_ratio=("is_negative", "mean"),
)

hourly_stats["negative_percentage"] = hourly_stats["negative_ratio"] * 100

hourly_stats = hourly_stats.reindex(range(24))

print("\nHourly statistics:")
print(hourly_stats.round(2))


# 4. Plot hourly negative percentage

plt.figure(figsize=settings.HOURLY_FIGURE_SIZE)

plt.plot(hourly_stats.index, hourly_stats["negative_percentage"], marker="o")

plt.axhline(
    df["is_negative"].mean() * 100, color="red", linestyle="--", label="Overall average"
)

plt.title("Negative Comments by Hour")
plt.xlabel(f"Hour of Day ({settings.TIMEZONE})")
plt.ylabel("Negative Comments (%)")
plt.xticks(range(24))
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()

plt.savefig(settings.ROBERTA_NEGATIVE_FIGURE, dpi=settings.FIGURE_DPI)
plt.close()


# 5. Separate night and day

df["period"] = df["hour"].apply(
    lambda hour: "night" if hour in settings.NIGHT_HOURS else "day"
)


# 6. Compare night and day

period_stats = df.groupby("period").agg(
    total_comments=("sentiment", "count"),
    negative_comments=("is_negative", "sum"),
    negative_ratio=("is_negative", "mean"),
    average_word_count=("word_count", "mean"),
)

period_stats["negative_percentage"] = period_stats["negative_ratio"] * 100

print("\nNight vs Day:")
print(period_stats.round(2))


# 7. Calculate difference

night_ratio = period_stats.loc["night", "negative_ratio"]
day_ratio = period_stats.loc["day", "negative_ratio"]

difference = (night_ratio - day_ratio) * 100

print(f"\nNight negativity: {night_ratio:.2%}")
print(f"Day negativity: {day_ratio:.2%}")
print(f"Difference: {difference:.2f} percentage points")


# 8. Chi-square test

contingency_table = pd.crosstab(df["period"], df["is_negative"])

print("\nContingency table:")
print(contingency_table)

chi2, p_value, dof, expected = chi2_contingency(
    contingency_table, correction=settings.CHI_SQUARE_CORRECTION
)

print(f"\nChi-square: {chi2:.4f}")
print(f"P-value: {p_value:.6g}")
print(f"Degrees of freedom: {dof}")
print(f"Minimum expected count: {expected.min():.2f}")


# 9. Conclusion

if p_value < settings.ALPHA:
    print("Statistically significant difference.")

    if night_ratio > day_ratio:
        print("Night comments are more negative.")
    else:
        print("Day comments are more negative.")

else:
    print("No statistically significant difference.")


# 10. Plot night vs day

plt.figure(figsize=settings.COMPARISON_FIGURE_SIZE)

plt.bar(
    ["Night", "Day"],
    [night_ratio * 100, day_ratio * 100],
    color=["slateblue", "orange"],
)

plt.title("Night vs Day Negativity")
plt.ylabel("Negative Comments (%)")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(settings.NIGHT_VS_DAY_FIGURE, dpi=settings.FIGURE_DPI)
plt.close()


# 11. Save statistics

hourly_stats.to_csv(settings.HOURLY_STATISTICS_FILE)
period_stats.to_csv(settings.PERIOD_STATISTICS_FILE)

print("\nStatistical analysis completed!")
