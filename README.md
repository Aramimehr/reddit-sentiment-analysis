# Reddit Temporal Sentiment Analysis

**Does Reddit get more negative after midnight?**

A configurable Python pipeline for collecting Reddit comments, analyzing sentiment with RoBERTa, and testing how negative-comment proportions vary throughout the day. Select a community and experiment profile in one configuration file; each experiment has its own data and output directories.

Python · Pandas · Hugging Face Transformers · RoBERTa · SciPy · Scikit-learn · Matplotlib

## London experiment

The historical run analyzed **11,261 valid comments** from r/london, collected for November 1–7, 2025 (UTC), and analyzed using London local time.

| Period | Comments | Predicted negative | Negative share | Mean words |
| --- | ---: | ---: | ---: | ---: |
| Night (00:00–05:59) | 1,029 | 400 | 38.87% | 34.46 |
| Rest of day (06:00–23:59) | 10,232 | 4,187 | 40.92% | 31.06 |

The observed difference was **−2.05 percentage points** (night minus rest of day). The reported chi-square test with Yates' correction gave χ² = 1.5406, df = 1, p = 0.214527. At α = 0.05, there was insufficient evidence of a difference in negative-comment proportions. This does not establish that the proportions are equal. Night comments were approximately 11% longer on average, a descriptive finding only.

![Negative share by London local hour](outputs/london_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png)

![Night versus rest of day](outputs/london_2025-11-01_2025-11-07/figures/statistics/night_vs_day.png)

### Activity and comment length

![Comment counts by hour](outputs/london_2025-11-01_2025-11-07/figures/eda/hourly_comments.png)

![Average word count by hour](outputs/london_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png)

### Model and evaluation

The default classifier is [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), an English-oriented sentiment model. No model training or fine-tuning is performed.

The historical London evaluation used 83 of 100 sampled comments (17 uncertain annotations excluded): accuracy 75.90%, negative-class F1 0.81, macro F1 0.74, weighted F1 0.76. These are agreement scores with LLM-generated reference labels, not independently human-validated accuracy. The same sample informed the original model selection. Full inference produced 4,896 neutral, 4,587 negative and 1,778 positive predictions. Confidence is the model's score for the selected class, not sentiment intensity or a calibrated probability of correctness.

Historical charts and tables are retained from the previous release: EDA images were converted from the shared originals, and statistical outputs were reconstructed from reported aggregate counts. No comment-level dataset is reconstructed or bundled.

## Repository structure

```text
reddit-sentiment-pipeline/
├── scripts/
│   ├── settings.py
│   ├── collect_data.py
│   ├── analysis.py
│   ├── validation.py
│   ├── evaluate_roberta.py
│   ├── sentiment_roberta.py
│   └── statistical_analysis.py
├── data/
│   └── <run_name>/
│       ├── raw/
│       ├── processed/
│       └── validation/
├── outputs/
│   └── <run_name>/
│       ├── figures/
│       │   ├── eda/
│       │   ├── evaluation/
│       │   └── statistics/
│       └── tables/
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

Paths are anchored to the repository, and each script creates its required directories automatically.

## Installation

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

The collector requires access to Arctic Shift, and the first model run requires access to Hugging Face unless the model is cached. Dependencies are not pinned because the original environment's versions were not provided.

## Configuration

Select `ACTIVE_INDEX` in `scripts/settings.py`:

| Index | Subreddit | Timezone |
| ---: | --- | --- |
| 0 | london | Europe/London |
| 1 | berlin | Europe/Berlin |
| 2 | toronto | America/Toronto |
| 3 | newyork | America/New_York |
| 4 | paris | Europe/Paris |
| 5 | tokyo | Asia/Tokyo |

All profiles inherit `DEFAULTS` and may override collection dates, API settings, sampling, model, batch size, device, token limit, night hours, significance level and plot settings. The default dates are November 1–7, 2025 (inclusive UTC days); use `device = -1` for CPU or `0` for the first supported GPU.

A run is stored under `<subreddit>_<start_date>_<end_date>` by default. To separate variants with the same community and dates, set a unique `run_name`. Keep the same active profile across stages. Reusing the same run name reuses its paths. The collector appends; other generated files overwrite, except the protected validation CSV.

The default model is English-oriented. For Berlin and other multilingual communities, validate on the relevant languages or choose an appropriate multilingual classifier with the expected `negative`, `neutral`, `positive` labels and token limit. Only the London historical results are documented here; other profiles are configuration examples.

## Workflow

### 1. Collect and prepare

```bash
python scripts/collect_data.py
python scripts/analysis.py
```

The collector queries the [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift) archive in hourly UTC intervals, retries failed requests and skips intervals after retry exhaustion. It appends to `data/<run_name>/raw/<subreddit>.jsonl`. Preparation removes duplicate IDs, missing text/time, and deleted or empty comments, then derives local time, weekday, weekend, character count and word count.

### 2. Create and annotate a reference sample

```bash
python scripts/validation.py
```

This samples directly from the cleaned dataset, independently of any model predictions. Fill `data/<run_name>/validation/validation.csv` with `negative`, `neutral`, `positive`, or `uncertain` in `human_label`. Prefer independent human annotation. The original column name is preserved for compatibility; document if annotations come from an LLM instead. The script refuses to overwrite an existing file. If you have an existing labeled sample for the same dataset, keep it and skip sampling.

### 3. Evaluate the classifier

```bash
python scripts/evaluate_roberta.py
```

The evaluator uses the annotated text directly and reports accuracy, precision, recall and F1, excluding uncertain or blank labels. It saves a confusion matrix and per-comment predictions. No usable reference labels means the evaluator stops with an explanatory message.

### 4. Full inference and statistics

```bash
python scripts/sentiment_roberta.py
python scripts/statistical_analysis.py
```

Inference reads the cleaned dataset directly; validation and evaluation are recommended but not required for execution. The statistical stage computes hourly negative shares, compares 00:00–05:59 with the rest of the day (configurable), and applies a chi-square independence test to negative versus non-negative predictions. The default significance level is 0.05, with continuity correction for a 2×2 table.

## Generated files

All paths below are relative to the selected run directory.

| Script | Output |
| --- | --- |
| `collect_data.py` | `data/.../raw/<subreddit>.jsonl` |
| `analysis.py` | `data/.../processed/processed_<subreddit>.csv`; `outputs/.../figures/eda/hourly_comments.png`, `hourly_word_count.png` |
| `validation.py` | `data/.../validation/validation.csv` |
| `evaluate_roberta.py` | `data/.../validation/roberta_validation.csv`; `outputs/.../figures/evaluation/roberta_confusion_matrix.png` |
| `sentiment_roberta.py` | `data/.../processed/sentiment_roberta_<subreddit>.csv` |
| `statistical_analysis.py` | `outputs/.../figures/statistics/roberta_hourly_negative.png`, `night_vs_day.png`; `outputs/.../tables/hourly_statistics.csv`, `period_statistics.csv` |

## Upgrading an existing checkout

The RoBERTa-only release retains the previous experiment folder names and file paths for all remaining stages. Keep your local raw and processed data, labeled validation CSVs, RoBERTa predictions, and relevant outputs. No model rerun is necessary if the existing predictions correspond to the same experiment settings. Replace the scripts and documentation with the new files and remove the two retired scripts (`sentiment.py` and `evaluate.py`). Remove obsolete figure folders and files only after checking their contents or backing them up. The distribution intentionally excludes local comment-level CSVs so that existing labels are not overwritten.

## Limitations and data privacy

- Archive coverage, response limits and skipped requests may affect completeness; a new collection may not reproduce the historical counts.
- Community local time is a reference clock, not the actual location or sleep schedule of each commenter.
- Negative sentiment is not synonymous with anger. Sarcasm, truncation, language and domain differences may affect predictions.
- A small LLM-annotated reference sample is not a substitute for independent human evaluation.
- The chi-square test assumes independent observations; comments in the same thread may be correlated. The reported inference is exploratory, not causal.
- Raw comments and comment-level CSVs are excluded by `.gitignore`. If already tracked, they must be removed from Git's index separately. Review the applicable source terms before collection or redistribution.

## Code quality

```bash
python -m pip install ruff
ruff check --fix
ruff format
ruff check
```
