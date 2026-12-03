from pathlib import Path
from urllib.parse import urljoin

BASE_URL = "https://arctic-shift.photon-reddit.com"
COMMENT_ENDPOINT = "api/comments/search"
COMMENT_URL = urljoin(BASE_URL, COMMENT_ENDPOINT)

# Paths are relative to the repository, not the current working directory.
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
VALIDATION_DIR = DATA_DIR / "validation"

OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
EDA_FIGURES_DIR = FIGURES_DIR / "eda"
VADER_FIGURES_DIR = FIGURES_DIR / "vader"
EVALUATION_FIGURES_DIR = FIGURES_DIR / "evaluation"
STATISTICS_FIGURES_DIR = FIGURES_DIR / "statistics"
TABLES_DIR = OUTPUT_DIR / "tables"
