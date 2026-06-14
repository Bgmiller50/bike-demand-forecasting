from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
SQL_DIR = PROJECT_ROOT / "sql"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_ZIP_FILENAME = "bike_sharing.zip"
RAW_CSV_FILENAME = "day.csv"
PROCESSED_FILENAME = "daily_demand.csv"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

RANDOM_STATE = 42
TEST_SIZE = 0.2  # chronological — last 20% of days

# casual + registered sum to cnt — excluded to prevent leakage
LEAKAGE_COLUMNS = ["casual", "registered", "cnt"]
DROP_COLUMNS = ["instant"]

NUMERIC_FEATURES = [
    "season",
    "yr",
    "mnth",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
]

TARGET = "demand"

SEASON_LABELS = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
WEATHER_LABELS = {1: "Clear", 2: "Mist/Cloud", 3: "Light precip", 4: "Heavy precip"}

FEATURE_LABELS = {
    "season": "Season (1–4)",
    "yr": "Year flag (0=2011, 1=2012)",
    "mnth": "Month (1–12)",
    "holiday": "Holiday flag",
    "weekday": "Day of week (0–6)",
    "workingday": "Working day flag",
    "weathersit": "Weather situation",
    "temp": "Normalized temperature",
    "atemp": "Normalized feeling temperature",
    "hum": "Normalized humidity",
    "windspeed": "Normalized wind speed",
    "demand": "Total daily bike rentals",
}


def rel_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)
