# Reddit Temporal Sentiment Analysis

**Does Reddit get more negative after midnight — or just more talkative?**

An exploratory, configurable Python pipeline for collecting Reddit comments, measuring sentiment with RoBERTa, and investigating how sentiment and comment length vary across local hours.

Python · Pandas · Hugging Face Transformers · RoBERTa · SciPy · Scikit-learn · Matplotlib

## Key findings

- **16,363 comments** analyzed for sentiment across London, Berlin and Tokyo.
- Four communities explored for hourly activity and mean comment length (including Toronto).
- No consistent increase in predicted negativity after midnight across the three sentiment datasets.
- The highest hourly mean word count occurred at 03:00 in London and 04:00 in Tokyo and Toronto. Berlin showed a local peak at 02:00, but its maximum was at 22:00.

These are exploratory observations about sampled comments, not evidence that individuals become more talkative or that nighttime causes a change in mood.

## Experiments and results

The collection configuration covers November 1–7, 2025 (inclusive UTC days). Hours are converted to the configured community's local timezone. The following results were recomputed from the exported hourly aggregate counts, using a common definition of night (00:00–05:59) and rest of day (06:00–23:59). Toronto currently has EDA figures only.

### 1. Does negativity increase after midnight?

| Community | Total comments | Night (negative / total) | Rest of day (negative / total) | Difference (pp) | χ² | p-value |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [r/london](outputs/london_2025-11-01_2025-11-07/tables/hourly_statistics.csv) | 11,261 | 38.87% (400/1,029) | 40.92% (4,187/10,232) | −2.05 | 1.5406 | 0.214527 |
| [r/berlin](outputs/berlin_2025-11-01_2025-11-07/tables/hourly_statistics.csv) | 2,829 | 34.15% (56/164) | 26.30% (701/2,665) | +7.84 | 4.4564 | 0.034771 |
| [r/tokyo](outputs/tokyo_2025-11-01_2025-11-07/tables/hourly_statistics.csv) | 2,273 | 30.98% (136/439) | 28.24% (518/1,834) | +2.74 | 1.1631 | 0.280833 |
| r/toronto | — | — | — | — | — | Pending |

Tests use 2×2 chi-square independence tests with Yates' continuity correction (df = 1, nominal α = 0.05). Negative predictions are compared with all non-negative predictions. Differences are night minus rest of day, in percentage points (pp).

London and Tokyo did not show statistically significant differences under this definition. Berlin showed a nominally significant increase, but the result is exploratory, sensitive to the time window, and subject to classifier language limitations. P-values are not adjusted for multiple comparisons; applying a Holm correction across these three common-window tests leaves none significant at 0.05. Failure to reject the null does not prove equal proportions.

<details>
<summary>Time-window sensitivity and original exported results</summary>

The supplied period tables for Berlin and Tokyo match a contiguous night interval of 19:00–07:59 when reconciled against the hourly counts, whereas London used 00:00–05:59. The original run settings for Berlin and Tokyo were not supplied. The following alternative-window tests are recomputed from the hourly tables, using 19:00–07:59 for all three communities.

| Community | Night negative share | Rest-of-day negative share | Difference (pp) | p-value |
| --- | ---: | ---: | ---: | ---: |
| London | 40.27% | 41.05% | −0.78 | 0.419986 |
| Berlin | 24.24% | 28.18% | −3.94 | 0.025968 |
| Tokyo | 32.05% | 25.63% | +6.42 | 0.000856 |

Berlin's direction reverses and Tokyo shows a significant increase in this wider window. This is a sensitivity analysis, not a basis for selecting a preferred window by its p-value. The original period tables and night-vs-day figures are retained unchanged; for Berlin and Tokyo they do **not** represent the common-window results above.

Original period tables: [London](outputs/london_2025-11-01_2025-11-07/tables/period_statistics.csv) · [Berlin](outputs/berlin_2025-11-01_2025-11-07/tables/period_statistics.csv) · [Tokyo](outputs/tokyo_2025-11-01_2025-11-07/tables/period_statistics.csv).

</details>

#### Hourly negative-comment proportions

| London | Berlin | Tokyo |
| --- | --- | --- |
| ![London hourly negativity](outputs/london_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png) | ![Berlin hourly negativity](outputs/berlin_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png) | ![Tokyo hourly negativity](outputs/tokyo_2025-11-01_2025-11-07/figures/statistics/roberta_hourly_negative.png) |

### 2. Are late-night comments longer?

The most interesting unexpected pattern appeared in the hourly mean word count. In three of four communities, the maximum occurred during the 03:00 or 04:00 hour.

| Community | Hour of highest mean | Approx. words per comment | Observation |
| --- | --- | ---: | --- |
| London | 03:00 | 43.6 | Elevated mean at 02:00–05:00 |
| Tokyo | 04:00 | 43.7 | Rising mean from 00:00 to 04:00 |
| Toronto | 04:00 | 40.3 | Early-morning peak |
| Berlin | 22:00 | 38.0 | Local peak at 02:00, but not a sustained rise through 04:00 |

Values are approximate readings from the supplied EDA plots, not recomputed from individual comments. London's exported period means are 34.46 words at night versus 31.06 during the rest of the day (about 11% higher). Early-hour samples can be small: Berlin had only 8 comments in the 03:00 hour and 10 in the 04:00 hour; Tokyo had 43 and 65, respectively. No inferential test of word count has been performed. Means can be sensitive to unusually long comments and differences in discussion topics and commenter composition.

| London | Tokyo |
| --- | --- |
| ![London hourly mean word count](outputs/london_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) | ![Tokyo hourly mean word count](outputs/tokyo_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) |
| **Toronto** | **Berlin** |
| ![Toronto hourly mean word count](outputs/toronto_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) | ![Berlin hourly mean word count](outputs/berlin_2025-11-01_2025-11-07/figures/eda/hourly_word_count.png) |

<details>
<summary>Hourly comment activity plots</summary>

| London | Berlin |
| --- | --- |
| ![London hourly counts](outputs/london_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) | ![Berlin hourly counts](outputs/berlin_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) |
| **Tokyo** | **Toronto** |
| ![Tokyo hourly counts](outputs/tokyo_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) | ![Toronto hourly counts](outputs/toronto_2025-11-01_2025-11-07/figures/eda/hourly_comments.png) |

</details>

### Model and evaluation

The default classifier is [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), an English-oriented sentiment model. No model training or fine-tuning is performed.

The historical London evaluation used 83 of 100 sampled comments (17 uncertain annotations excluded): accuracy 75.90%, negative-class F1 0.81, macro F1 0.74, weighted F1 0.76. These are agreement scores with LLM-generated reference labels, not independently human-validated accuracy. The same sample informed the original model selection. London's full inference produced 4,896 neutral, 4,587 negative and 1,778 positive predictions. Confidence is the score for the selected class, not sentiment intensity or a calibrated probability of correctness.

Berlin and Tokyo evaluation metrics are not available in the supplied outputs; no accuracy is claimed for those communities. German-language comments in particular may be poorly handled by the default English-oriented classifier. The older VADER comparison is preserved in the first release; the current pipeline uses RoBERTa only.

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

The default model is English-oriented. For Berlin and other multilingual communities, validate on the relevant languages or choose an appropriate multilingual classifier with the expected `negative`, `neutral`, `positive` labels and token limit. London, Berlin and Tokyo have sentiment results; Toronto has EDA results only. New York and Paris are configuration examples.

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
- The early-morning word-count pattern was identified after inspecting plots; it remains an exploratory hypothesis.
- The chi-square test assumes independent observations; comments in the same thread may be correlated. The reported inference is exploratory, not causal.
- Raw comments and comment-level CSVs are excluded by `.gitignore`. If already tracked, they must be removed from Git's index separately. Review the applicable source terms before collection or redistribution.

## Next steps

- Validate predictions with independent human annotations, including language-specific evaluation and multilingual sentiment models where appropriate.
- Collect longer time windows and audit missing collection intervals.
- Test the comment-length pattern on a fresh dataset using prespecified hours, medians, uncertainty intervals and thread-aware inference.
- Complete Toronto sentiment analysis and compare communities using the same time-window definition.

## Code quality

```bash
python -m pip install ruff
ruff check --fix
ruff format
ruff check
```
