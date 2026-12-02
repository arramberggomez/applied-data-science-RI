"""Central configuration: paths, dataset constants and experiment settings.

Every other module imports from here, so changing an experiment (target pollutant,
forecast horizon, split dates...) only requires editing this file.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # untouched download from Kaggle
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned data and feature matrix

MODELS_DIR = PROJECT_ROOT / "models"  # fitted estimators (.joblib)
REPORT_DIR = PROJECT_ROOT / "report"  # LaTeX report + generated figures/tables
FIGURES_DIR = REPORT_DIR / "figures"
TABLES_DIR = REPORT_DIR / "tables"

# File names of the artefacts produced by each pipeline stage
CLEAN_FILE = PROCESSED_DIR / "pollution_clean.parquet"
FEATURES_FILE = PROCESSED_DIR / "features.parquet"

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# TODO: confirm the slug matches the link in Project_Description.pdf
KAGGLE_DATASET = "sogun3/uspollution"
RAW_FILENAME = "pollution_us_2000_2016.csv"

POLLUTANTS: tuple[str, ...] = ("NO2", "O3", "SO2", "CO")

# Columns that identify a monitoring station after cleaning (snake_case)
STATION_KEYS: list[str] = ["state_code", "county_code", "site_num"]
STATION_ID = "station_id"
DATE_COL = "date"

# ---------------------------------------------------------------------------
# Forecasting task
# ---------------------------------------------------------------------------
TARGET_POLLUTANT = "O3"  # pollutant whose AQI we forecast
HORIZON_DAYS = 1  # forecast t + HORIZON_DAYS from information up to t
TARGET_COL = f"target_{TARGET_POLLUTANT.lower()}_aqi_t{HORIZON_DAYS}"

# Feature engineering
LAGS: tuple[int, ...] = (1, 2, 3, 7, 14, 28)
ROLLING_WINDOWS: tuple[int, ...] = (3, 7, 30)

# Chronological split (inclusive end dates). Never shuffle time series.
TRAIN_END = "2013-12-31"
VALID_END = "2014-12-31"  # test = everything after VALID_END
N_CV_SPLITS = 5  # folds for TimeSeriesSplit during tuning

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Modelling (moved out of notebooks/02_modelling.ipynb)
# ---------------------------------------------------------------------------
# Ridge: penalty strengths searched by GridSearchCV (log-spaced 1e-2 .. 1e4)
RIDGE_ALPHA_GRID: tuple[float, ...] = (1e-2, 1e-1, 1e0, 1e1, 1e2, 1e3, 1e4)

# Random forest (no hyperparameter search; these are near-defaults + subsampling)
RF_PARAMS: dict = dict(
    n_estimators=100,  # number of trees; more = more stable average, slower
    max_samples=0.3,  # each tree sees a random 30% of the training rows (bootstrap)
    max_features=0.5,  # each split chooses among a random half of the features
    min_samples_leaf=10,  # at least 10 training days in every leaf (limits overfitting)
    n_jobs=-1,  # use all CPU cores
    random_state=RANDOM_STATE,  # reproducible results
)

# XGBoost starting settings (6b in the notebook tunes them; see tune_xgb / best_xgb_params)
XGB_PARAMS: dict = dict(
    n_estimators=2000,  # max number of trees; early stopping usually stops much sooner
    learning_rate=0.05,  # how much each new tree corrects the previous ones
    max_depth=6,  # how many splits deep each tree can go
    min_child_weight=5,  # min amount of data in a leaf (bigger = less overfitting)
    subsample=0.8,  # each tree sees a random 80% of the rows
    colsample_bytree=0.8,  # ... and a random 80% of the features
    tree_method="hist",  # fast histogram-based training
    objective="reg:squarederror",  # the loss being minimised
    eval_metric="mae",  # metric watched on the early-stopping set
    early_stopping_rounds=50,  # stop if that metric hasn't improved for 50 trees
    random_state=RANDOM_STATE,  # reproducible results
    n_jobs=-1,  # use all CPU cores
)
EARLY_STOP_FRAC = 0.1  # most recent share of training rows used for early stopping

# XGBoost random hyperparameter search (tune_xgb)
TUNE_XGB = True  # whether to run the search before training XGBoost
N_TRIALS = 15  # how many random combinations to try
XGB_SEARCH_SPACE: dict = {
    "max_depth": [4, 6, 8, 10],
    "learning_rate": [0.03, 0.05, 0.1],
    "min_child_weight": [1, 5, 20, 50],
    "subsample": [0.7, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [1, 5, 10],  # L2 penalty on the leaf values
    "objective": ["reg:squarederror", "reg:absoluteerror"],  # loss: squared vs absolute
}

# Evaluation (notebooks/02_modelling.ipynb, section 8+)
MIN_DAYS = 100  # stations with fewer validation days are left out of per-station scores
BASELINE = "persistence"  # reference model for "skill" (1 - MAE_model / MAE_baseline)
BACKTEST_YEARS: tuple[int, ...] = (2010, 2011, 2012, 2013, 2014)  # rolling backtest

# Feature groups for the ablation study (notebook 8b); see feature_groups()
CALENDAR_FEATURES: tuple[str, ...] = ("month", "day_of_week", "is_weekend", "doy_sin", "doy_cos")
SPATIAL_FEATURES: tuple[str, ...] = (f"{TARGET_POLLUTANT.lower()}_aqi_state_others",)


def feature_groups(columns) -> dict[str, list[str]]:
    """Sort every feature column into one of four groups, in cumulative-ablation order.

    1. own O3 history  2. + other pollutants  3. + calendar  4. + spatial
    Raises if a column is not assigned to any group (fail loudly on new features).
    """
    columns = list(columns)
    own_prefix = f"{TARGET_POLLUTANT.lower()}_"
    other_prefixes = tuple(p.lower() + "_" for p in POLLUTANTS if p != TARGET_POLLUTANT)
    own_o3 = [c for c in columns if c.startswith(own_prefix) and c not in SPATIAL_FEATURES]
    others = [c for c in columns if c.startswith(other_prefixes)]
    groups = {
        "own O3 history": own_o3,
        "+ other pollutants": others,
        "+ calendar": [c for c in CALENDAR_FEATURES if c in columns],
        "+ spatial": [c for c in SPATIAL_FEATURES if c in columns],
    }
    unassigned = set(columns) - {c for cols in groups.values() for c in cols}
    if unassigned:
        raise ValueError(f"features without a group: {sorted(unassigned)}")
    return groups


def ensure_dirs() -> None:
    """Create every output directory used by the pipeline (idempotent)."""
    for d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, TABLES_DIR):
        d.mkdir(parents=True, exist_ok=True)
