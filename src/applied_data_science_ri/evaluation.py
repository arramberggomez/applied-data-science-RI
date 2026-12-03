"""Evaluation: metrics, per-station scoring, significance tests, ablation, backtest.

Converted from notebooks/02_modelling.ipynb (section 3 + sections 8b-8c; see the
"Moving this into src/" checklist there).

We forecast a separate time series at every station, so every model is scored
station by station and then summarised across stations. Each station counts once,
however many days it has or however polluted it is; a single pooled score would be
dominated by stations with the most rows and the highest ozone.

Per-station metrics:
  * MAE:   average error in AQI points.
  * RMSE:  penalises large misses more (pollution episodes).
  * bias:  mean of prediction - observed (systematic over/under-prediction).
  * skill: 1 - MAE_model / MAE_baseline at that station. The MASE idea
           (Hyndman & Koehler, 2006): removes differences in ozone level and
           variability between stations. Positive = beats the baseline there.

Stations with fewer than MIN_DAYS validation days are left out: scores too noisy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression

from . import config, features, models
from .utils import timer


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Metrics for one model's predictions at one station (or pooled)."""
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)  # >0 = over-predicted
    return {
        "MAE": float(np.abs(err).mean()),  # average size of the miss, in AQI points
        "RMSE": float(np.sqrt((err**2).mean())),  # like MAE but big misses count more
        "bias": float(err.mean()),  # average signed miss: <0 = predicts too low on average
        "n_days": len(err),  # how many days the score is based on
    }


def station_metrics(
    y: pd.Series,
    preds: pd.DataFrame,
    stations: pd.Series,
    baseline: str = config.BASELINE,
    min_days: int | None = None,
) -> pd.DataFrame:
    """One row per (station, model).

    ``preds`` has one column per model, row-aligned with ``y``; ``stations`` has
    the station id per row. ``skill`` = 1 - MAE_model / MAE_baseline per station
    (0.15 -> 15% smaller error than the baseline; negative -> worse).
    """
    min_days = config.MIN_DAYS if min_days is None else min_days
    y = y.to_numpy(dtype=float)
    station_arr = stations.to_numpy()
    rows = []
    # .indices gives {station_id: array of row positions for that station}
    for station, idx in preds.groupby(station_arr).indices.items():
        if len(idx) < min_days:  # too few days -> score would be too noisy, skip the station
            continue
        for model in preds.columns:
            scores = regression_metrics(y[idx], preds[model].to_numpy()[idx])
            rows.append({"station": station, "model": model, **scores})
    table = pd.DataFrame(rows)
    # Skill = 1 - MAE_model / MAE_baseline, computed separately at each station.
    if baseline in preds.columns and len(table):
        base_mae = table[table["model"] == baseline].set_index("station")["MAE"]
        table["skill"] = 1 - table["MAE"] / table["station"].map(base_mae)
    return table


def summarise_stations(per_station: pd.DataFrame) -> pd.DataFrame:
    """One row per model: distribution of the per-station scores (best model first)."""
    summary = per_station.groupby("model").agg(
        stations=("MAE", "size"),  # number of stations scored
        MAE_mean=("MAE", "mean"),  # average station MAE
        MAE_median=("MAE", "median"),  # MAE of the "typical" station
        RMSE_median=("RMSE", "median"),
        bias_median=("bias", "median"),
        skill_median=("skill", "median"),  # headline number: typical improvement over baseline
        skill_p10=("skill", lambda s: s.quantile(0.1)),  # skill at the worst 10% of stations
        pct_beat_persistence=("skill", lambda s: 100 * (s > 0).mean()),  # % of stations improved
    )
    return summary.sort_values("MAE_mean")


def evaluate_models(
    models: dict[str, BaseEstimator],
    X: pd.DataFrame,
    y: pd.Series,
    stations: pd.Series,
    extra_preds: dict[str, np.ndarray] | None = None,
    min_days: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score models station by station; return (summary per model, scores per station).

    ``extra_preds``: forecasts that don't come from an estimator on X
    (e.g. the seasonal climatology), one array per model, row-aligned with X.
    """
    # Step 1: one column of predictions per fitted model, same row order as X.
    preds = pd.DataFrame({name: m.predict(X) for name, m in models.items()}, index=X.index)
    for name, pred in (extra_preds or {}).items():
        preds[name] = np.asarray(pred, dtype=float)
    # Step 2: score each station separately, then summarise across stations.
    per_station = station_metrics(y, preds, stations, min_days=min_days)
    return summarise_stations(per_station), per_station


def paired_station_test(mae_wide: pd.DataFrame, a: str, b: str) -> dict:
    """Compare model a vs model b on the SAME stations (paired), using per-station MAE.

    Daily errors at a station are autocorrelated, so stations are the independent
    units. Wilcoxon signed-rank test on per-station MAE differences (no normality
    assumption). ``wins`` = share of stations where model a has the lower MAE;
    ``median_diff`` < 0 = model a typically better.
    """
    diff = (mae_wide[a] - mae_wide[b]).dropna()  # < 0 at a station = model a was better there
    if np.allclose(diff, 0):  # identical predictions (e.g. ridge vs linear), nothing to test
        return {"comparison": f"{a} vs {b}", "median_diff": 0.0, "wins": np.nan, "p_value": np.nan}
    return {
        "comparison": f"{a} vs {b}",
        "median_diff": diff.median(),  # typical MAE difference in AQI points (negative = a better)
        "wins": (diff < 0).mean(),  # share of stations where a beats b
        "p_value": wilcoxon(diff).pvalue,  # small (< 0.05) -> difference unlikely to be chance
    }


def paired_station_comparisons(
    mae_wide: pd.DataFrame, baseline: str = config.BASELINE
) -> pd.DataFrame:
    """Every model vs the baseline, then every pair of real models, paired by station."""
    models_vs_base = [m for m in mae_wide.columns if m != baseline]
    pairs = [(m, baseline) for m in models_vs_base]
    pairs += [(a, b) for i, a in enumerate(models_vs_base) for b in models_vs_base[i + 1 :]]
    return pd.DataFrame([paired_station_test(mae_wide, a, b) for a, b in pairs])


def run_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    stations_valid: pd.Series,
    feature_groups: dict[str, list[str]] | None = None,
    min_days: int | None = None,
    xgb_params: dict | None = None,
) -> pd.DataFrame:
    """Add feature groups one at a time, re-fitting each model (notebook 8b).

    Each step tests one modelling assumption; groups are added cumulatively in
    order. Models re-fitted per step: linear, random forest, XGBoost, scored
    per station on the validation set against a persistence baseline.
    ``xgb_params`` (e.g. the tuned settings) override config.XGB_PARAMS.
    Returns a long table: one row per (step, model).
    """
    groups = config.feature_groups(X_train.columns) if feature_groups is None else feature_groups
    rows, cols = [], []  # cols grows by one group at each step
    # Persistence needs no feature groups; it is the reference for skill.
    base = models.PersistenceBaseline().fit(X_train, y_train).predict(X_valid)
    for step, group in groups.items():
        cols = cols + group
        with timer(f"ablation: {step}"):
            # Re-fit each model using ONLY the columns added so far.
            preds = pd.DataFrame(
                {
                    "persistence": base,
                    "linear": models.make_linear(LinearRegression())
                    .fit(X_train[cols], y_train)
                    .predict(X_valid[cols]),
                    "random_forest": models.make_rf()
                    .fit(X_train[cols], y_train)
                    .predict(X_valid[cols]),
                }
            )
            preds["xgboost"] = models.fit_xgb(X_train[cols], y_train, xgb_params).predict(
                X_valid[cols]
            )
        # Score per station, as in evaluate_models, and keep the headline columns.
        scores = station_metrics(y_valid, preds, stations_valid, min_days=min_days)
        summary = summarise_stations(scores).drop(index="persistence")
        rows.append(
            summary[["MAE_mean", "skill_median", "pct_beat_persistence"]]
            .assign(features=step, n_features=len(cols))
            .reset_index()
        )
    return pd.concat(rows, ignore_index=True)


def backtest(
    df: pd.DataFrame,
    years: list[int] | tuple[int, ...] = config.BACKTEST_YEARS,
    min_days: int | None = None,
    xgb_params: dict | None = None,
) -> pd.DataFrame:
    """Rolling backtest: does the ranking hold every year? (notebook 8c)

    For each year Y, train on every target date up to 31 Dec of Y-1 and score year
    Y, station by station (expanding window). Only years up to the validation year
    are used by default; the test period stays untouched. Ridge is left out (it
    matched plain linear regression exactly); adds a climatology reference.
    ``xgb_params`` (e.g. the tuned settings) override config.XGB_PARAMS.
    Returns one row per (year, model).
    """
    tdate = features.target_dates(df)
    rows = []
    for year in years:
        # Expanding window: train on ALL earlier years, test on this year only.
        tr = df[tdate.dt.year < year].sort_values([config.DATE_COL, config.STATION_ID])
        te = df[tdate.dt.year == year]
        X_tr, y_tr = features.split_xy(tr)
        X_te, y_te = features.split_xy(te)
        with timer(f"backtest {year}"):
            # Same forecasts as evaluate_models, refitted from scratch for this year.
            preds = pd.DataFrame(
                {
                    "persistence": models.PersistenceBaseline().fit(X_tr, y_tr).predict(X_te),
                    "climatology": models.climatology_forecast(tr, te),
                    "linear": models.make_linear(LinearRegression()).fit(X_tr, y_tr).predict(X_te),
                    "random_forest": models.make_rf().fit(X_tr, y_tr).predict(X_te),
                    "xgboost": models.fit_xgb(X_tr, y_tr, xgb_params).predict(X_te),
                }
            )
        scores = station_metrics(y_te, preds, te[config.STATION_ID], min_days=min_days)
        rows.append(summarise_stations(scores).assign(year=year).reset_index())
    return pd.concat(rows, ignore_index=True)
