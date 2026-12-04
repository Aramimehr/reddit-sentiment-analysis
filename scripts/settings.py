from pathlib import Path
from urllib.parse import urljoin

# Change only this index to select a configured experiment (zero-based).
ACTIVE_INDEX = 0

# Shared options; any profile can override these keys.
DEFAULTS = {
    "start_date": "2025-11-01",
    "end_date": "2025-11-07",
    "base_url": "https://arctic-shift.photon-reddit.com",
    "comment_endpoint": "api/comments/search",
    "request_timeout": 60,
    "request_retries": 3,
    "retry_delay": 5,
    "api_limit": "auto",
    "api_sort": "asc",
    "validation_size": 100,
    "random_seed": 42,
    "vader_positive_threshold": 0.05,
    "vader_negative_threshold": -0.05,
    "roberta_model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "batch_size": 8,
    "device": -1,  # CPU; use 0 for the first supported GPU.
    "max_length": 512,
    "night_hours": [0, 1, 2, 3, 4, 5],
    "alpha": 0.05,
    "chi_square_correction": True,
    "figure_dpi": 150,
    "hourly_figure_size": (12, 5),
    "comparison_figure_size": (6, 5),
}

# Add new profiles here. Dates define UTC collection intervals.
# Optional "run_name" distinguishes variants with identical subreddit and dates.
EXPERIMENTS = [
    {"subreddit": "london", "timezone": "Europe/London"},  # 0
    {"subreddit": "berlin", "timezone": "Europe/Berlin"},  # 1
    {"subreddit": "toronto", "timezone": "America/Toronto"},  # 2
    {"subreddit": "newyork", "timezone": "America/New_York"},  # 3
    {"subreddit": "paris", "timezone": "Europe/Paris"},  # 4
    {"subreddit": "tokyo", "timezone": "Asia/Tokyo"},  # 5
]

if not 0 <= ACTIVE_INDEX < len(EXPERIMENTS):
    raise ValueError(f"Invalid ACTIVE_INDEX: {ACTIVE_INDEX}")

CONFIG = DEFAULTS | EXPERIMENTS[ACTIVE_INDEX]
SUBREDDIT = CONFIG["subreddit"]
TIMEZONE = CONFIG["timezone"]
START_DATE = CONFIG["start_date"]
END_DATE = CONFIG["end_date"]

RUN_NAME = CONFIG.get("run_name", f"{SUBREDDIT}_{START_DATE}_{END_DATE}")
if Path(RUN_NAME).name != RUN_NAME or RUN_NAME in ("", ".", ".."):
    raise ValueError("run_name must be a single safe folder name")

COMMENT_URL = urljoin(CONFIG["base_url"], CONFIG["comment_endpoint"])
REQUEST_TIMEOUT = CONFIG["request_timeout"]
REQUEST_RETRIES = CONFIG["request_retries"]
RETRY_DELAY = CONFIG["retry_delay"]
API_LIMIT = CONFIG["api_limit"]
API_SORT = CONFIG["api_sort"]
# Required by downstream analysis; do not remove these fields.
API_FIELDS = "id,body,created_utc,score,subreddit,link_id"

VALIDATION_SIZE = CONFIG["validation_size"]
RANDOM_SEED = CONFIG["random_seed"]
VADER_POSITIVE_THRESHOLD = CONFIG["vader_positive_threshold"]
VADER_NEGATIVE_THRESHOLD = CONFIG["vader_negative_threshold"]
ROBERTA_MODEL = CONFIG["roberta_model"]
BATCH_SIZE = CONFIG["batch_size"]
DEVICE = CONFIG["device"]
MAX_LENGTH = CONFIG["max_length"]
NIGHT_HOURS = CONFIG["night_hours"]
ALPHA = CONFIG["alpha"]
CHI_SQUARE_CORRECTION = CONFIG["chi_square_correction"]
FIGURE_DPI = CONFIG["figure_dpi"]
HOURLY_FIGURE_SIZE = CONFIG["hourly_figure_size"]
COMPARISON_FIGURE_SIZE = CONFIG["comparison_figure_size"]
LABELS = ["negative", "neutral", "positive"]

# Paths are anchored to the repository, not the current working directory.
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / RUN_NAME
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VALIDATION_DIR = DATA_DIR / "validation"

OUTPUT_DIR = ROOT_DIR / "outputs" / RUN_NAME
FIGURES_DIR = OUTPUT_DIR / "figures"
EDA_FIGURES_DIR = FIGURES_DIR / "eda"
VADER_FIGURES_DIR = FIGURES_DIR / "vader"
EVALUATION_FIGURES_DIR = FIGURES_DIR / "evaluation"
STATISTICS_FIGURES_DIR = FIGURES_DIR / "statistics"
TABLES_DIR = OUTPUT_DIR / "tables"

RAW_FILE = RAW_DIR / f"{SUBREDDIT}.jsonl"
PROCESSED_FILE = PROCESSED_DIR / f"processed_{SUBREDDIT}.csv"
VADER_FILE = PROCESSED_DIR / f"sentiment_{SUBREDDIT}.csv"
ROBERTA_FILE = PROCESSED_DIR / f"sentiment_roberta_{SUBREDDIT}.csv"
VALIDATION_FILE = VALIDATION_DIR / "validation.csv"
ROBERTA_VALIDATION_FILE = VALIDATION_DIR / "roberta_validation.csv"

# Figure and table paths.
HOURLY_COMMENTS_FIGURE = EDA_FIGURES_DIR / "hourly_comments.png"
HOURLY_WORD_COUNT_FIGURE = EDA_FIGURES_DIR / "hourly_word_count.png"
VADER_SENTIMENT_FIGURE = VADER_FIGURES_DIR / "hourly_sentiment.png"
VADER_NEGATIVE_FIGURE = VADER_FIGURES_DIR / "hourly_negative.png"
VADER_CONFUSION_FIGURE = EVALUATION_FIGURES_DIR / "confusion_matrix.png"
ROBERTA_CONFUSION_FIGURE = EVALUATION_FIGURES_DIR / "roberta_confusion_matrix.png"
ROBERTA_NEGATIVE_FIGURE = STATISTICS_FIGURES_DIR / "roberta_hourly_negative.png"
NIGHT_VS_DAY_FIGURE = STATISTICS_FIGURES_DIR / "night_vs_day.png"
HOURLY_STATISTICS_FILE = TABLES_DIR / "hourly_statistics.csv"
PERIOD_STATISTICS_FILE = TABLES_DIR / "period_statistics.csv"

# Each script creates only the directories it needs.
