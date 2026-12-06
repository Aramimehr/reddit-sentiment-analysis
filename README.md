# Reddit Temporal Sentiment Analysis

**Random Experiments #01 — Do people leave more negative comments at night?**

I've always enjoyed seeing people use their technical skills to explore random questions out of curiosity. I wanted to start doing the same, so I asked ChatGPT for a few simple experiment ideas. One suggestion was to investigate whether people leave more negative comments at night.

The sentiment results did not consistently support that idea. But while exploring the hourly word counts, I noticed a pattern that led me to a different question: **why do comments tend to be longer in the early hours of the morning in some communities?**

This repository contains a configurable Python pipeline for collecting Reddit comments, classifying sentiment with RoBERTa, and analyzing hourly patterns.

Python · Pandas · Hugging Face Transformers · RoBERTa · SciPy · Scikit-learn · Matplotlib

## Key findings

- **33,822 comments** analyzed across six city-based Reddit communities.
- The share of comments classified as negative was lower at night in four communities and higher in two. The original hypothesis was not consistently supported.
- In **four of six communities**, the highest hourly average comment length occurred during the 02:00, 03:00 or 04:00 hour.
- The word-count pattern is exploratory and has not been tested for statistical significance.

## Experiments and results

The collection configuration covers November 1–7, 2025 (inclusive UTC days). Comment timestamps are converted to each community's configured local timezone.

For this comparison, **night = 19:00–06:59** (7 PM to 7 AM, excluding 7 AM), and **day = 07:00–18:59**. These windows are applied consistently to all six communities.

### 1. Does negativity increase at night?

| Community | Total comments | Night (negative / total) | Day (negative / total) | Difference (pp) | p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| [London](outputs/london_2025-11-01_2025-11-07/tables/hourly_statistics.csv) | 11,261 | 40.29% (1,694/4,205) | 41.00% (2,893/7,056) | -0.72 | 0.467018 |
| [Toronto](outputs/toronto_2025-11-01_2025-11-07/tables/hourly_statistics.csv) | 10,296 | 41.61% (1,455/3,497) | 46.55% (3,165/6,799) | -4.94 | 0.000002 |
| [New York](outputs/newyork_2025-11-01_2025-11-07/tables/hourly_statistics.csv) | 4,861 | 51.90% (656/1,264) | 53.21% (1,914/3,597) | -1.31 | 0.440564 |
| [Berlin](outputs/berlin_2025-11-01_2025-11-07/tables/hourly_statistics.csv) | 2,829 | 24.02% (234/974) | 28.19% (523/1,855) | -4.17 | 0.019520 |
| [Paris](outputs/paris_2025-11-01_2025-11-07/tables/hourly_statistics.csv) | 2,302 | 14.11% (125/886) | 12.92% (183/1,416) | +1.18 | 0.453594 |
| [Tokyo](outputs/tokyo_2025-11-01_2025-11-07/tables/hourly_statistics.csv) | 2,273 | 30.70% (315/1,026) | 27.19% (339/1,247) | +3.52 | 0.072436 |

Tests use 2×2 chi-square tests of independence with Yates' continuity correction (df = 1, nominal α = 0.05). Negative predictions are compared with all non-negative predictions. Differences are night minus day, in percentage points (pp).

Berlin and Toronto showed nominally significant decreases in the share of negative comments; only Toronto remains significant after Holm correction across the six tests. Tokyo and Paris showed increases, but neither was statistically significant at the nominal 0.05 level under this common time window. London and New York showed non-significant decreases. These results do not establish that people become more or less negative at night in general.

> **Reproducibility note:** The values above were recomputed from the six exported `hourly_statistics.csv` files using the same 12-hour night window. The original `period_statistics.csv` files and `night_vs_day.png` figures were generated under different time-window settings and should not be used as evidence for this exact comparison until regenerated. The available hourly tables contain sentiment counts, not hourly word-count aggregates, so night/day word-count means for this revised window cannot be reconstructed from them.

<details>
<summary>Hourly negative-comment proportions (all six communities)</summary>

| **New York** | **London** |
| --- | --- |
| ![New York roberta_hourly_negative](outputs/newyork_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png) | ![London roberta_hourly_negative](outputs/london_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png) |

| **Tokyo** | **Toronto** |
| --- | --- |
| ![Tokyo roberta_hourly_negative](outputs/tokyo_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png) | ![Toronto roberta_hourly_negative](outputs/toronto_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png) |

| **Berlin** | **Paris** |
| --- | --- |
| ![Berlin roberta_hourly_negative](outputs/berlin_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png) | ![Paris roberta_hourly_negative](outputs/paris_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png) |

</details>

### 2. An unexpected pattern: 2–4 AM

While looking at the hourly average comment length, I noticed that four communities had their highest mean word count during the 02:00–04:00 hours.

| Community | Hour of highest mean (local time) | Approx. words per comment |
| --- | ---: | ---: |
| New York | 02:00 | 37.2 |
| London | 03:00 | 43.6 |
| Tokyo | 04:00 | 43.7 |
| Toronto | 04:00 | 40.3 |
| Berlin | 22:00 | 38.0 |
| Paris | 16:00 | 40.9 |

Values are approximate readings from the original EDA plots. Berlin also has a local peak at 02:00, and Paris has a local peak at 03:00. Neither has its daily maximum in the early-morning window.

#### Hourly average word count

| **New York** | **London** |
| --- | --- |
| ![New York hourly_word_count](outputs/newyork_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) | ![London hourly_word_count](outputs/london_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) |

| **Tokyo** | **Toronto** |
| --- | --- |
| ![Tokyo hourly_word_count](outputs/tokyo_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) | ![Toronto hourly_word_count](outputs/toronto_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) |

| **Berlin** | **Paris** |
| --- | --- |
| ![Berlin hourly_word_count](outputs/berlin_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) | ![Paris hourly_word_count](outputs/paris_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) |

The plots suggest an interesting pattern, not a universal rule. Hourly means can be affected by small sample sizes, unusually long comments, discussion topics and commenter composition. No separate inferential test of word count has been performed.

The new question I'd like to investigate is: **why might comments be longer in the early hours of the morning?**

<details>
<summary>Hourly comment activity plots</summary>

| **New York** | **London** |
| --- | --- |
| ![New York hourly_comments](outputs/newyork_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) | ![London hourly_comments](outputs/london_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) |

| **Tokyo** | **Toronto** |
| --- | --- |
| ![Tokyo hourly_comments](outputs/tokyo_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) | ![Toronto hourly_comments](outputs/toronto_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) |

| **Berlin** | **Paris** |
| --- | --- |
| ![Berlin hourly_comments](outputs/berlin_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) | ![Paris hourly_comments](outputs/paris_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) |

</details>

## Model and evaluation

The default classifier is [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), an English-oriented sentiment model. No model training or fine-tuning is performed.

The historical London evaluation used 83 of 100 sampled comments (17 uncertain annotations excluded): accuracy 75.90%, negative-class F1 0.81, macro F1 0.74, weighted F1 0.76. These are agreement scores with LLM-generated reference labels, not independently human-validated accuracy. The same sample informed the original model selection. London's full inference produced 4,896 neutral, 4,587 negative and 1,778 positive predictions. Confidence is the score for the selected class, not sentiment intensity or a calibrated probability of correctness.

Independent evaluation metrics for the other five communities are not available in the supplied outputs; no accuracy is claimed for them. The default English-oriented classifier may perform poorly on non-English and mixed-language comments, including those in Berlin and Paris. The older VADER comparison is preserved in the first release; the current pipeline uses RoBERTa only.

## Repository structure

```text
reddit-sentiment-analysis/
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

Use Python 3.11 or newer. Clone the repository and create a virtual environment:

```bash
git clone https://github.com/Aramimehr/reddit-sentiment-analysis.git
cd reddit-sentiment-analysis
```

From the repository root:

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

The default model is English-oriented. For Berlin and other multilingual communities, validate on the relevant languages or choose an appropriate multilingual classifier with the expected `negative`, `neutral`, `positive` labels and token limit. All six profiles have sentiment and EDA results in the latest experiment outputs.

To reproduce the common night/day comparison in this README, set the shared `night_hours` in `DEFAULTS` (and remove or align any profile-specific overrides):

```python
"night_hours": [19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6],
```

Select each profile and rerun `statistical_analysis.py` using its existing RoBERTa predictions to regenerate the period table and comparison figure. A fresh sentiment inference is not necessary if matching predictions are already available.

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

Inference reads the cleaned dataset directly; validation and evaluation are recommended but not required for execution. The statistical stage computes hourly negative shares, compares the configured night hours with the remaining hours (set 19:00–06:59 for this experiment), and applies a chi-square independence test to negative versus non-negative predictions. The default significance level is 0.05, with continuity correction for a 2×2 table.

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
- The early-morning word-count pattern was identified after inspecting plots; it remains an exploratory hypothesis.
- The chi-square test assumes independent observations; comments in the same thread may be correlated. The reported inference is exploratory, not causal.
- Raw comments and comment-level CSVs are excluded by `.gitignore`. If already tracked, they must be removed from Git's index separately. Review the applicable source terms before collection or redistribution.

## Next steps

- Validate predictions with independent human annotations, including language-specific evaluation and multilingual sentiment models where appropriate.
- Collect longer time windows and audit missing collection intervals.
- Test the comment-length pattern on a fresh dataset using prespecified hours, medians, uncertainty intervals and thread-aware inference.
- Regenerate the exported night/day period tables and figures with the shared 12-hour definition.
- Explore whether early-morning word-count peaks persist across new dates, communities and discussion topics.

## Code quality

```bash
python -m pip install ruff
ruff check --fix
ruff format
ruff check
```

## Author

**Alireza Aramimehr** · [GitHub](https://github.com/Aramimehr)

Random Experiments #01.
