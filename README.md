# Reddit Temporal Sentiment Analysis

**Does Reddit get more negative after midnight?**

A configurable data science pipeline for investigating whether the proportion of negative Reddit comments changes across the day. The first experiment uses [r/london](https://www.reddit.com/r/london/); other communities can be selected in a single configuration file. The workflow collects Reddit comments, cleans and enriches the data, compares two sentiment classifiers, and tests the night-versus-rest-of-day hypothesis.

Python · Pandas · Matplotlib · VADER · RoBERTa · SciPy · Scikit-learn

## Key findings

The original run analyzed **11,261 valid comments** from the requested collection period of November 1–7, 2025, using London local time.

| Period | Total comments | Predicted negative | Negative share | Mean words |
| --- | ---: | ---: | ---: | ---: |
| Night (00:00–05:59) | 1,029 | 400 | 38.87% | 34.46 |
| Rest of day (06:00–23:59) | 10,232 | 4,187 | 40.92% | 31.06 |

- Difference in negative share (night minus rest of day): **−2.05 percentage points**.
- Chi-square test with Yates' correction: **χ² = 1.5406**, df = 1, **p = 0.214527**.
- At α = 0.05, the null hypothesis was not rejected. The sample does **not** provide sufficient evidence of a difference in negative-comment proportions between the two periods.
- Night comments averaged about 11% more words. This is a descriptive observation; no significance test for comment length was performed in this version.

![Share of predicted negative comments across the day](outputs/london_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png)

![Negative-comment share at night and during the rest of the day](outputs/london_2025-11-01_2025-11-07/figures/statistics/night_vs_day.png)

### Activity and comment length

![Comment counts by London local hour](outputs/london_2025-11-01_2025-11-07/figures/eda/hourly_comments.png)

![Average comment word count by London local hour](outputs/london_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png)

### Model comparison

VADER was used as the initial baseline, then compared with [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest). Both were evaluated on the same 83 comments with usable reference labels, from a random sample of 100. Seventeen uncertain labels were excluded.

| Metric | VADER | RoBERTa |
| --- | ---: | ---: |
| Accuracy | 51.81% | **75.90%** |
| Negative-class F1 | 0.60 | **0.81** |
| Macro F1 | 0.50 | **0.74** |
| Weighted F1 | 0.53 | **0.76** |

The majority-class accuracy baseline on this sample was 55.42%. RoBERTa was selected for the full dataset, producing 4,896 neutral, 4,587 negative and 1,778 positive predictions. The reference annotations were generated with an LLM, not independently human-validated; these scores measure agreement with those annotations, not established ground-truth accuracy. Model selection and comparison used the same sample.

## Repository structure

```text
reddit-sentiment-pipeline/
├── scripts/
│   ├── settings.py
│   ├── collect_data.py
│   ├── analysis.py
│   ├── sentiment.py
│   ├── validation.py
│   ├── evaluate.py
│   ├── evaluate_roberta.py
│   ├── sentiment_roberta.py
│   └── statistical_analysis.py
├── data/
│   └── <run_name>/
│       ├── raw/             # Original JSONL (local only)
│       ├── processed/       # Clean and sentiment CSVs (local only)
│       └── validation/      # Reference labels (local only)
├── outputs/
│   └── <run_name>/
│       ├── figures/
│       │   ├── eda/
│       │   ├── vader/
│       │   ├── evaluation/
│       │   └── statistics/
│       └── tables/          # Aggregate CSVs
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

All paths are resolved relative to the repository using `pathlib`; output folders are created automatically. There is no need to change the current working directory for data paths to resolve correctly.

## Getting started

Use Python 3.11 or newer. From the repository root, create a virtual environment and install the dependencies:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

The first RoBERTa run needs access to Hugging Face to download model files (unless already cached). Data collection needs access to the Arctic Shift API. CPU inference is supported by the workflow; hardware and package versions may affect runtime. Dependencies are not version-pinned because the original environment's exact versions were not provided.

## Configuration: one index per experiment

Open `scripts/settings.py` and change only `ACTIVE_INDEX` to select a predefined profile.

| Index | Subreddit | Analysis timezone |
| ---: | --- | --- |
| 0 | london | Europe/London |
| 1 | berlin | Europe/Berlin |
| 2 | toronto | America/Toronto |
| 3 | newyork | America/New_York |
| 4 | paris | Europe/Paris |
| 5 | tokyo | Asia/Tokyo |

Only London has historical results included. The remaining profiles are configuration examples, not verified collections. The default models are English-oriented; choose and validate appropriate classifiers for other languages before interpreting results.

`DEFAULTS` contains shared collection dates (inclusive UTC days), API options, retry settings, VADER thresholds, sample size and random seed, RoBERTa model, batch size, device, token limit, night hours, alpha, chi-square continuity correction and plot settings. Each dictionary in `EXPERIMENTS` can override any shared option.

For example, append a new Toronto profile and set `ACTIVE_INDEX = 6`:

```python
{
    "subreddit": "toronto",
    "timezone": "America/Toronto",
    "start_date": "2025-11-08",
    "end_date": "2025-11-14",
    "batch_size": 16,
}
```

The default run name is `<subreddit>_<start_date>_<end_date>`. All stages share this name, for both `data/` and `outputs/`. Changing the subreddit or dates separates results automatically. To keep two variants with the same subreddit and dates separate (for example different models, timezones or night definitions), provide a distinct `run_name` in the profile. Reusing the same run name reuses its files. The collector appends; the other generated outputs overwrite, except the protected validation CSV. Keep the same active profile throughout a run. Model overrides must support the three expected sentiment labels and an appropriate token limit.

For a new experiment, collect fresh data, create fresh reference annotations and evaluate both models. London model scores do not automatically generalize. The timezone represents the selected community's reference clock, not the actual location of commenters.

## Running the workflow

Run the following commands in order from the repository root.

### 1. Collect and prepare the data

```bash
python scripts/collect_data.py
python scripts/analysis.py
python scripts/sentiment.py
```

The collector requests comments from the [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift) archive for the selected profile, in hourly UTC intervals over the configured inclusive dates. It retries failed requests and skips an interval if all retries fail. It appends to `data/<run_name>/raw/<subreddit>.jsonl`; use an empty or backed-up raw file for a fresh collection. The preparation step removes duplicate IDs, missing text/time values and deleted or empty comments. It then extracts the selected local time, weekday, weekend, character count and word count. VADER assigns compound scores and sentiment labels.

### 2. Create and annotate the validation sample

```bash
python scripts/validation.py
```

Open `data/<run_name>/validation/validation.csv` and fill the `human_label` column with `negative`, `neutral`, `positive`, or `uncertain`. For independent validation, use a human annotator who does not see either model's predictions. The filename and column are retained for compatibility with the original project; the historical sample used LLM-generated annotations.

**If you already have the original labeled CSV, place it in `data/<run_name>/validation/validation.csv` and skip this command.** The script refuses to overwrite an existing validation file. Ensure its IDs match the processed dataset before comparing models. Recollection can produce a different set of comments.

### 3. Evaluate the models

```bash
python scripts/evaluate.py
python scripts/evaluate_roberta.py
```

Compare accuracy, precision, recall and F1, and inspect the confusion matrices. Uncertain or blank reference labels are not included. The VADER evaluator matches rows by comment ID; the RoBERTa evaluator predicts directly from the reference sample. For a fair comparison, confirm that both report the same number of evaluated comments.

### 4. Run full sentiment inference and statistical analysis

```bash
python scripts/sentiment_roberta.py
python scripts/statistical_analysis.py
```

By default, the final inference processes comments in batches of eight with a 512-token input limit; both are configurable. It saves the predicted sentiment class and the model's confidence score (not emotional intensity). The statistical script computes hourly negative shares, compares night with the rest of the day, and applies a two-sided chi-square independence test to negative versus non-negative predictions. By default it uses the continuity correction for the 2×2 table and a significance threshold of 0.05. Night is defined as 00:00–05:59 local time unless overridden.

### Existing local data

To migrate an earlier copy of this project without re-running the models, move or copy the existing CSVs into the new locations:

For the original London experiment, keep `ACTIVE_INDEX = 0`. Move your existing files as follows (the previous ZIP used the middle column):

| Original flat path | Previous ZIP path | New path under `data/london_2025-11-01_2025-11-07/` |
| --- | --- | --- |
| `data/raw/london.jsonl` | `data/raw/london.jsonl` | `raw/london.jsonl` |
| `data/processed_london.csv` | `data/processed/processed_london.csv` | `processed/processed_london.csv` |
| `data/sentiment_london.csv` | `data/processed/sentiment_london.csv` | `processed/sentiment_london.csv` |
| `data/sentiment_roberta_london.csv` | `data/processed/sentiment_roberta_london.csv` | `processed/sentiment_roberta_london.csv` |
| `data/validation.csv` | `data/validation/validation.csv` | `validation/validation.csv` |
| `data/roberta_validation.csv` | `data/validation/roberta_validation.csv` | `validation/roberta_validation.csv` |

The supplied local London validation CSV is included in the ZIP and excluded from Git. Existing London charts and aggregate tables are already in the new output directory. Move any additional locally generated figures from your earlier `outputs/figures/` into `outputs/london_2025-11-01_2025-11-07/figures/`, retaining their category folders.

If the full RoBERTa CSV is available, run only the final statistical script to regenerate its results.

## Generated outputs

| Script | Output under `outputs/<run_name>/` |
| --- | --- |
| `analysis.py` | `figures/eda/hourly_comments.png`, `figures/eda/hourly_word_count.png` |
| `sentiment.py` | `figures/vader/hourly_sentiment.png`, `figures/vader/hourly_negative.png` |
| `evaluate.py` | `figures/evaluation/confusion_matrix.png` |
| `evaluate_roberta.py` | `figures/evaluation/roberta_confusion_matrix.png` |
| `statistical_analysis.py` | `figures/statistics/roberta_hourly_negative.png`, `figures/statistics/night_vs_day.png`, `tables/hourly_statistics.csv`, `tables/period_statistics.csv` |

The checked-in historical aggregate statistics were reconstructed from the original run's console counts; the period mean word counts retain the two-decimal precision printed in that run. The two EDA images are the original shared charts converted to PNG. The statistical figures were regenerated from the reported aggregate counts, without inventing comment-level data. The VADER plots and confusion matrices are generated by their scripts and are not included as historical images because their original files were not supplied.

## Limitations

- This is an exploratory, single-subreddit, one-week sample, not a representative sample of all Reddit users.
- Archive coverage, skipped requests and response limits may affect completeness. A new collection may not reproduce the original counts.
- London local time is a time-zone convention, not proof of each author's location or sleep schedule.
- Negative sentiment is not synonymous with anger. Sarcasm, context, truncation and domain differences can affect model predictions.
- The comparison uses a small LLM-annotated sample with uncertain items removed. An independent human-labeled test set would strengthen confidence in the results.
- The chi-square test treats observations as independent; comments from the same thread may be correlated. The reported p-value is therefore preliminary. Failure to reject the null does not establish equivalence or causality.

## Data and privacy

Raw comments, processed comment-level CSVs and reference annotations are intentionally excluded from Git by `.gitignore`. They are generated or provided locally. The repository can be shared with scripts, aggregate tables and figures without redistributing comment text. Check the source platform and archive's applicable terms before collecting or redistributing data. No license for third-party Reddit content is granted here.

## Code quality

Optional Ruff setup:

```bash
python -m pip install ruff
ruff check --fix
ruff format
ruff check
```

## Next steps

- Independently validate a larger labeled sample.
- Investigate whether night comments are statistically longer.
- Check collection completeness and account for thread-level dependence.
- Repeat the experiment across additional weeks and communities.
