"""Paths and constants shared by every stage."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_RAW = PROJECT_ROOT / "results" / "raw"
RESULTS_FIG = PROJECT_ROOT / "results" / "figures"
RDATA_FILE = DATA_RAW / "trainsData.RData"
SUBMISSIONS_DIR = DATA_RAW / "group_submissions"

# Counts stated in the challenge sheet. The loader stops if the file differs.
N_TRAIN, N_TEST = 1859, 465

RANDOM_STATE = 42

# Cross-validation used for every comparison in the project.
CV_FOLDS = 5
CV_REPEATS = 10

# A journey counts as severely delayed above this Nottingham delay (ten minutes, as in the group report).
SEVERE_DELAY_SECONDS = 600

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
STATIONS = ["Leeds", "Sheffield", "Nottingham"]
