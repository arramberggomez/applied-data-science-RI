"""Models: baselines, machine-learning models, time-aware split, tuning, training.

Converted from notebooks/02_modelling.ipynb (see the "Moving this into src/" checklist
there). Splitting is always chronological, never shuffled (config.TRAIN_END /
config.VALID_END). Missing values are handled inside each model: linear models impute
with the training median; tree models handle NaNs natively.

Models compared: persistence + seasonal-climatology baselines -> OLS -> Ridge (tuned)
-> random forest -> XGBoost (optionally tuned, see tune_xgb).

Fitted estimators are saved to models/<name>.joblib with save_model / load_model.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import config, features
from .utils import log, timer

# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


class PersistenceBaseline(RegressorMixin, BaseEstimator):
    """Predict tomorrow's O3 AQI = today's O3 AQI ("tomorrow = today").

    Inheriting from the sklearn base classes gives it the usual .fit / .predict
    interface, so it is evaluated with exactly the same code as the real models.
    If today's value is missing it falls back to the 3-day mean, then to the
    training mean, so it always returns a prediction.
    """

    def __init__(
        self,
        column: str = features.TARGET_AQI,  # today's O3 AQI
        fallback: str = f"{features.TARGET_AQI}_roll3",  # mean O3 AQI of the last 3 days
    ):
        self.column = column
        self.fallback = fallback

    def fit(self, X: pd.DataFrame, y: pd.Series) -> PersistenceBaseline:
        # Nothing to learn except a last-resort value for rows where everything is
        # missing. (sklearn convention: attributes learned in fit end with "_")
        self.fallback_value_ = float(np.nanmean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # today's value -> else 3-day mean -> else training mean. Always a number.
        pred = X[self.column].fillna(X[self.fallback]).fillna(self.fallback_value_)
        return pred.to_numpy(dtype=float)


def climatology_forecast(train_df: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Seasonal climatology baseline.

    Forecast = average O3 AQI for this station in this calendar month (month of the
    target day), learned from ``train_df``. Falls back to the all-station month mean,
    then to the overall training mean, for stations or months missing from train.
    Needs the station id, which split_xy drops, so it works on split DataFrames.
    """
    hist = pd.DataFrame(
        {
            "station": train_df[config.STATION_ID].to_numpy(),
            "month": features.target_dates(train_df).dt.month.to_numpy(),
            "y": train_df[config.TARGET_COL].to_numpy(),
        }
    )
    by_station_month = hist.groupby(["station", "month"])["y"].mean()  # main lookup table
    by_month = hist.groupby("month")["y"].mean()  # fallback: all stations together

    month = features.target_dates(df).dt.month.to_numpy()
    key = pd.MultiIndex.from_arrays([df[config.STATION_ID].to_numpy(), month])
    pred = by_station_month.reindex(key).to_numpy()  # NaN where station/month not in train
    # Fill the gaps: first with the all-station month mean, then with the overall mean.
    pred = np.where(np.isnan(pred), by_month.reindex(month).to_numpy(), pred)
    return np.where(np.isnan(pred), hist["y"].mean(), pred)


# ---------------------------------------------------------------------------
# Linear models
# ---------------------------------------------------------------------------


def make_linear(reg: BaseEstimator) -> Pipeline:
    """Chain impute -> scale -> regressor, fitted together.

    Because the imputer and scaler live inside the pipeline, they learn their
    medians / means only from the data the model is trained on (no leakage from
    validation folds).
      1. SimpleImputer: replace NaN with the training column median
      2. StandardScaler: put every feature on the same scale (mean 0, std 1)
      3. reg: the regression model itself
    """
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), reg)


def make_ridge_search() -> GridSearchCV:
    """Ridge with alpha tuned by time-ordered cross-validation.

    Searches config.RIDGE_ALPHA_GRID with TimeSeriesSplit(N_CV_SPLITS); each fold
    trains on earlier rows and validates on the rows right after (never the past).
    Scoring is MAE; refit on all data with the best alpha afterwards.
    """
    return GridSearchCV(
        make_linear(Ridge()),
        param_grid={"ridge__alpha": list(config.RIDGE_ALPHA_GRID)},
        cv=TimeSeriesSplit(n_splits=config.N_CV_SPLITS),
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )


# ---------------------------------------------------------------------------
# Random forest
# ---------------------------------------------------------------------------


def make_rf() -> RandomForestRegressor:
    """Random forest with config.RF_PARAMS.

    Missing values are passed straight to the trees, which learn which side of
    each split NaNs should go to; no imputation or scaling needed.
    """
    return RandomForestRegressor(**config.RF_PARAMS)


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------


def fit_xgb(X: pd.DataFrame, y: pd.Series, params: dict | None = None) -> XGBRegressor:
    """Fit XGBoost on the older (1 - EARLY_STOP_FRAC) rows, early-stopping on the rest.

    X must be sorted by date. ``params`` override config.XGB_PARAMS.
    """
    model = XGBRegressor(**(params or config.XGB_PARAMS))
    cut = int(len(X) * (1 - config.EARLY_STOP_FRAC))  # row index where the last part starts
    model.fit(X.iloc[:cut], y.iloc[:cut], eval_set=[(X.iloc[cut:], y.iloc[cut:])], verbose=False)
    return model


def tune_xgb(X: pd.DataFrame, y: pd.Series, n_trials: int | None = None) -> pd.DataFrame:
    """Random hyperparameter search for XGBoost (notebook section 6b).

    Each trial draws one value per setting from config.XGB_SEARCH_SPACE, fits on the
    first 90% of the rows and early-stops + scores on the most recent 10% (a single
    forward-in-time holdout; the validation year is never used). Returns one row per
    trial sorted by holdout_MAE (best first), with ``trees`` = trees actually used.
    """
    n_trials = config.N_TRIALS if n_trials is None else n_trials
    rng = np.random.default_rng(config.RANDOM_STATE)  # fixed seed -> same trials every run
    rows = []
    for trial in range(n_trials):
        sampled = {k: v[rng.integers(len(v))] for k, v in config.XGB_SEARCH_SPACE.items()}
        # numpy scalars -> plain Python numbers (cleaner to print and pass to XGBoost)
        sampled = {k: (v.item() if hasattr(v, "item") else v) for k, v in sampled.items()}
        with timer(f"trial {trial}"):
            model = fit_xgb(X, y, {**config.XGB_PARAMS, **sampled})  # sampled override defaults
        # best_score = MAE on the holdout at the best tree; best_iteration = where it stopped
        rows.append({**sampled, "holdout_MAE": model.best_score, "trees": model.best_iteration + 1})
    return pd.DataFrame(rows).sort_values("holdout_MAE").reset_index(drop=True)  # best first


def best_xgb_params(trials: pd.DataFrame) -> dict:
    """Best settings from a tune_xgb table (ints restored for XGBoost)."""
    best = trials.drop(columns=["holdout_MAE", "trees"]).iloc[0].to_dict()
    # the DataFrame turned some integers into floats; XGBoost wants them back as ints
    return {
        k: (int(v) if k in ("max_depth", "min_child_weight", "reg_lambda") else v)
        for k, v in best.items()
    }


def tuned_xgb_params(
    X: pd.DataFrame, y: pd.Series, n_trials: int | None = None
) -> tuple[dict, pd.DataFrame]:
    """Run tune_xgb and return (merged XGB_PARAMS + best, full trials table)."""
    trials = tune_xgb(X, y, n_trials=n_trials)
    return {**config.XGB_PARAMS, **best_xgb_params(trials)}, trials


# ---------------------------------------------------------------------------
# Temporal split
# ---------------------------------------------------------------------------


def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the feature table into train / validation / test by date (no shuffling).

    Rows are assigned by the date of the TARGET (t + horizon), so a row from
    31 Dec 2013 whose target is 1 Jan 2014 goes to validation, not train.
    Each split is sorted by date (then station) so that TimeSeriesSplit, which
    splits by row position, only ever trains on the past. The test set is kept
    untouched until final evaluation.
    """
    target_date = features.target_dates(df)
    train_end = pd.Timestamp(config.TRAIN_END)
    valid_end = pd.Timestamp(config.VALID_END)
    in_train = target_date <= train_end  # targets up to 31 Dec 2013
    in_valid = (target_date > train_end) & (target_date <= valid_end)  # validation year
    in_test = target_date > valid_end  # afterwards (kept untouched)

    def by_date(part: pd.DataFrame) -> pd.DataFrame:
        # Sort oldest -> newest; later code takes "the last 10% of rows" to mean
        # "the most recent dates", which is only true after this sort.
        return part.sort_values([config.DATE_COL, config.STATION_ID]).reset_index(drop=True)

    return by_date(df[in_train]), by_date(df[in_valid]), by_date(df[in_test])


# ---------------------------------------------------------------------------
# Registry + training
# ---------------------------------------------------------------------------


def get_models(xgb_params: dict | None = None) -> dict[str, BaseEstimator]:
    """Every model to compare, keyed by name (fresh, unfitted copies).

    ``xgb_params`` overrides config.XGB_PARAMS for XGBoost (e.g. tuned values
    from tune_xgb). The seasonal climatology baseline is not an sklearn estimator
    here; it is added as an extra prediction at evaluation time.
    """
    return {
        "persistence": PersistenceBaseline(),
        "linear": make_linear(LinearRegression()),
        "ridge": make_ridge_search(),  # GridSearchCV: tunes alpha, then acts like the best Ridge
        "random_forest": make_rf(),
        "xgboost": XGBRegressor(**(xgb_params or config.XGB_PARAMS)),
    }


def train_all(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    xgb_params: dict | None = None,
    save: bool = True,
) -> dict[str, BaseEstimator]:
    """Fit every model from get_models, optionally saving each with save_model.

    X and y must be sorted by date (temporal_split does this). XGBoost is fitted
    on the older 90% with early stopping on the newest 10% (config.EARLY_STOP_FRAC).
    Hyperparameter tuning is done separately (tune_xgb); pass its result as
    ``xgb_params``. Returns dict: model name -> fitted model.
    """
    fitted: dict[str, BaseEstimator] = {}
    for name, model in get_models(xgb_params=xgb_params).items():
        with timer(f"fit {name}"):
            if name == "xgboost":
                # Same idea as fit_xgb: train on the older 90%, early-stop on the newest 10%.
                cut = int(len(X) * (1 - config.EARLY_STOP_FRAC))
                model.fit(
                    X.iloc[:cut],
                    y.iloc[:cut],
                    eval_set=[(X.iloc[cut:], y.iloc[cut:])],
                    verbose=200,  # print progress every 200 trees
                )
            else:
                model.fit(X, y)
        fitted[name] = model
        if save:
            save_model(model, name)  # models/<name>.joblib
    return fitted


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_model(model: BaseEstimator, name: str) -> None:
    """Save a fitted estimator to models/<name>.joblib."""
    path = config.MODELS_DIR / f"{name}.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    log.info("Saved model %s", path.name)


def load_model(name: str) -> BaseEstimator:
    """Load a fitted estimator saved by save_model."""
    return joblib.load(config.MODELS_DIR / f"{name}.joblib")
