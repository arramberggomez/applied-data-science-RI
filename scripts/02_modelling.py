"""Runnable conversion of notebooks/02_modelling.ipynb.

Forecast tomorrow's O3 AQI at each station (config.TARGET_COL) from information
known at the end of today. Persistence + seasonal-climatology baselines ->
linear / Ridge -> random forest -> XGBoost, scored per station on a held-out
validation year; plus XGBoost tuning, paired significance tests, ablation,
rolling backtest, and feature importance.

Cleaning and feature engineering are IMPORTED from the package, exactly the same
logic as the command-line pipeline (`just run ...`); reusable modelling /
evaluation code lives in applied_data_science_ri.models / .evaluation.

Usage:
    uv run python scripts/02_modelling.py [--nrows N] [--sample-stations N]
        [--save-artifacts] [--no-tune-xgb] [--n-trials N] [--min-days N]
        [--backtest-years 2010 2011 2012 2013 2014]

Requires the feature table: run `just run clean` + `just run features` first
(or this rebuilds it in memory; `just download` if the raw CSV is missing).

NOTE on methodology (see notebook):
  * `features.split_xy` separates X from y and drops ids / dates / the target.
  * Linear models can't take NaNs -> SimpleImputer(median) + StandardScaler
    inside the pipeline (no leakage from validation folds).
  * Ridge `alpha` tuned with TimeSeriesSplit on the training years.
  * XGBoost handles NaNs natively; early stopping uses the last 10% of training
    rows (most recent dates, since `train` is sorted by date); hyperparameters
    tuned with a random search on a forward-in-time holdout (never validation).
  * The test set is NOT touched until the final evaluation (section 10 below).
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from applied_data_science_ri import config, eda, evaluation, features, models
from applied_data_science_ri.utils import log, memory_usage_mb

pd.set_option("display.max_columns", 60)


def main(
    nrows: int | None = None,
    sample_stations: int | None = None,
    save_artifacts: bool = False,
    tune_xgb: bool = config.TUNE_XGB,
    n_trials: int = config.N_TRIALS,
    min_days: int = config.MIN_DAYS,
    backtest_years: list[int] | None = None,
) -> None:
    eda.set_style()  # the project's shared matplotlib style
    if backtest_years is None:
        backtest_years = list(config.BACKTEST_YEARS)

    # ------------------------------------------------------------------ 1. load
    # One row per station per day; columns = features + target (tomorrow's O3 AQI).
    feats = features.load_feature_table(nrows=nrows, save=save_artifacts)

    # Optional: keep only a random handful of stations so everything runs fast.
    if sample_stations:
        rng = np.random.default_rng(config.RANDOM_STATE)  # fixed seed -> same stations
        stations = feats[config.STATION_ID].unique()
        keep = rng.choice(stations, size=min(sample_stations, len(stations)), replace=False)
        feats = feats[feats[config.STATION_ID].isin(keep)].reset_index(drop=True)

    # Quick sanity check of what we loaded.
    print(f"{len(feats):,} rows x {feats.shape[1]} cols, {memory_usage_mb(feats):.0f} MB")
    print("Stations:", feats[config.STATION_ID].nunique())
    print("From", feats[config.DATE_COL].min().date(), "to", feats[config.DATE_COL].max().date())

    # ------------------------------------------------- 2. temporal split -> X / y
    # Split by date, never shuffled; rows assigned by the date of the target
    # (t + horizon). The test set is not touched until section 10.
    train, valid, test = models.temporal_split(feats)
    for name, part in [("train", train), ("valid", valid), ("test", test)]:
        print(
            f"{name:5s} {len(part):>10,} rows  "
            f"{part[config.DATE_COL].min().date()} -> {part[config.DATE_COL].max().date()}"
        )

    X_train, y_train = features.split_xy(train)
    X_valid, y_valid = features.split_xy(valid)
    print(X_train.shape, X_valid.shape)  # (rows, number of features)
    # Which features have the most missing values? (matters for the linear models)
    print(X_train.isna().mean().sort_values(ascending=False).head(10).round(3).to_string())

    # ------------------------------------------- 3. metrics (evaluation.py)
    # evaluation.regression_metrics / station_metrics / summarise_stations /
    # evaluate_models score every model station by station, then summarise.
    # See applied_data_science_ri.evaluation.

    # ------------------------------------- 4. baseline: persistence (tomorrow = today)
    persistence = models.PersistenceBaseline().fit(X_train, y_train)
    # Pooled first look on the whole validation year; per-station scores in section 8.
    print(
        "persistence (pooled):",
        evaluation.regression_metrics(y_valid, persistence.predict(X_valid)),
    )

    # 4b. second baseline: seasonal climatology
    # "Tomorrow is a typical day for this station and this time of year": mean O3
    # AQI per station + calendar month over training years; falls back to the
    # all-station month mean, then the overall mean. Needs station id, so it runs
    # on the split DataFrames and is passed to evaluate_models as extra_preds.
    clim_valid = models.climatology_forecast(train, valid)
    print("climatology (pooled):", evaluation.regression_metrics(y_valid, clim_valid))

    # -------------------------------------------- 5. linear models: OLS and Ridge
    # make_linear: SimpleImputer(median) -> StandardScaler -> reg, fitted together.
    # Ridge `alpha` tuned by GridSearchCV + TimeSeriesSplit; `ridge` model from
    # models.get_models uses models.make_ridge_search().
    # TODO: try SimpleImputer(add_indicator=True) so the model knows what was missing.

    # 5b. random forest (no imputation/scaling; NaNs handled natively)
    # models.make_rf() -> RandomForestRegressor(**config.RF_PARAMS)

    # ----------------------------------------------------------- 6. XGBoost
    # Gradient-boosted trees handle missing values natively (no imputation).
    # config.XGB_PARAMS holds starting settings; early stopping uses the last
    # config.EARLY_STOP_FRAC of training rows; validation year stays untouched.

    # 6b. XGBoost hyperparameter search (random search; best trial wins on MAE)
    xgb_params = None
    if tune_xgb:
        print(
            "Holdout MAE with the starting settings:",
            round(models.fit_xgb(X_train, y_train).best_score, 3),
        )
        xgb_params, xgb_trials = models.tuned_xgb_params(X_train, y_train, n_trials=n_trials)
        best_params = models.best_xgb_params(xgb_trials)
        print("Best:", best_params)
        print(xgb_trials.round(4).to_string(index=False))  # all trials, best at top
        if save_artifacts:
            xgb_trials.to_csv(config.TABLES_DIR / "xgb_tuning.csv", index=False)

    # -------------------------------------------- 7. train everything
    # models.get_models(xgb_params=...) -> fresh unfitted copies; train_all fits
    # each (XGBoost on the older 90%, early-stop on newest 10%) and saves joblibs.
    fitted = models.train_all(X_train, y_train, xgb_params=xgb_params, save=save_artifacts)
    print("Best ridge alpha:", fitted["ridge"].best_params_)
    print("XGBoost trees used:", fitted["xgboost"].best_iteration + 1)

    # ------------------------------------- 8. validation: per-station scoring
    # Score every model (plus the climatology forecast) station by station on the
    # validation year. summary -> one row per model; per_station -> per (station, model).
    summary, per_station = evaluation.evaluate_models(
        fitted,
        X_valid,
        y_valid,
        valid[config.STATION_ID],
        extra_preds={"climatology": clim_valid},
        min_days=min_days,
    )
    if save_artifacts:
        summary.rename_axis("model").reset_index().to_csv(
            config.TABLES_DIR / "metrics_valid_summary.csv", index=False
        )
        per_station.to_csv(config.TABLES_DIR / "metrics_valid_stations.csv", index=False)

    n_all = valid[config.STATION_ID].nunique()
    print(
        f"Scored {summary['stations'].iloc[0]} of {n_all} stations (>= {min_days} validation days)"
    )
    print(summary.round(3).to_string())

    # ---- station info + wide tables for plots / tests
    # one row per station: state, city; reshape per_station long -> wide
    station_info = valid.drop_duplicates(config.STATION_ID).set_index(config.STATION_ID)[
        ["state", "city"]
    ]
    mae_wide = per_station.pivot_table(index="station", columns="model", values="MAE")
    skill_wide = per_station.pivot_table(index="station", columns="model", values="skill")
    # Best model = first row of the summary (sorted by MAE), skipping persistence.
    best = summary.index[0] if summary.index[0] != "persistence" else summary.index[1]
    models_vs_base = [m for m in summary.index if m != "persistence"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    skill_wide[models_vs_base].plot.box(ax=axes[0], vert=False)
    axes[0].axvline(0, color="k", ls="--", lw=1)
    axes[0].set(xlabel="Skill vs persistence (per station)", title="Skill across stations")
    axes[1].scatter(mae_wide["persistence"], mae_wide[best], s=12, alpha=0.7)
    lim = [0, mae_wide[["persistence", best]].max().max() * 1.05]
    axes[1].plot(lim, lim, "k--", lw=1)  # the y = x line
    axes[1].set(
        xlim=lim,
        ylim=lim,
        xlabel="Persistence MAE",
        ylabel=f"{best} MAE",
        title="Station MAE: persistence vs best model",
    )
    fig.tight_layout()
    eda.save_fig(fig, "model_skill_across_stations")

    # ---- is the difference between two models real? paired Wilcoxon by station
    # `paired_station_comparisons` = every model vs persistence + every pair.
    comparisons = evaluation.paired_station_comparisons(mae_wide)
    print(comparisons.round(4).to_string(index=False))

    # ---- best and worst stations for the best model
    ranked = (
        skill_wide[[best]]
        .rename(columns={best: f"skill_{best}"})
        .join(mae_wide[["persistence", best]].add_prefix("MAE_"))
        .join(per_station[per_station["model"] == best].set_index("station")[["bias", "n_days"]])
        .join(station_info)
        .sort_values(f"skill_{best}")
    )
    print("\n10 stations where the best model helps least:")
    print(ranked.head(10).round(3).to_string())
    print("\n10 stations where it helps most:")
    print(ranked.tail(10).round(3).to_string())

    # ---- one station's validation year: observed vs predicted
    station_to_plot = ranked.index[0]  # worst station for the best model
    mask = (valid[config.STATION_ID] == station_to_plot).to_numpy()
    dates = valid.loc[mask, config.DATE_COL] + pd.Timedelta(days=config.HORIZON_DAYS)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(dates, y_valid[mask], color="k", lw=1.2, label="observed")
    for name in ["persistence", best]:
        ax.plot(dates, fitted[name].predict(X_valid[mask]), lw=1, alpha=0.8, label=name)
    info = station_info.loc[station_to_plot]
    ax.set(title=f"{station_to_plot} ({info['city']}, {info['state']})", ylabel="O3 AQI")
    ax.legend()
    fig.tight_layout()
    eda.save_fig(fig, "station_observed_vs_predicted")

    # -------------------------------------- 8b. which feature groups matter? (ablation)
    # config.feature_groups sorts columns into own O3 history / + other pollutants
    # / + calendar / + spatial (cumulative order); each step re-fits every model.
    feature_groups = config.feature_groups(X_train.columns)
    ablation = evaluation.run_ablation(
        X_train,
        y_train,
        X_valid,
        y_valid,
        valid[config.STATION_ID],
        feature_groups=feature_groups,
        min_days=min_days,
    )
    if save_artifacts:
        ablation.to_csv(config.TABLES_DIR / "ablation_valid.csv", index=False)
    # Median skill as a grid: rows = feature steps (in order), columns = models.
    print(
        ablation.pivot_table(index="features", columns="model", values="skill_median")
        .loc[list(feature_groups)]
        .round(3)
        .to_string()
    )

    # ------------------------------ 8c. does the ranking hold every year? (backtest)
    # Expanding window: train up to 31 Dec of Y-1, score year Y, per station.
    bt = evaluation.backtest(feats, backtest_years, min_days=min_days)
    if save_artifacts:
        bt.to_csv(config.TABLES_DIR / "backtest.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    bt.pivot_table(index="year", columns="model", values="MAE_mean").plot(ax=axes[0], marker="o")
    axes[0].set(ylabel="Mean station MAE", title="Backtest: mean MAE across stations")
    bt.pivot_table(index="year", columns="model", values="skill_median").drop(
        columns="persistence"
    ).plot(ax=axes[1], marker="o")
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[1].set(ylabel="Median skill vs persistence", title="Backtest: median station skill")
    fig.tight_layout()
    eda.save_fig(fig, "backtest")
    print(
        bt.pivot_table(index="year", columns="model", values=["MAE_mean", "skill_median"])
        .round(3)
        .to_string()
    )

    # ---- 8d. Hawaii check: share of validation rows per state where the
    # "other stations in the same state" feature is missing (1.0 = single station).
    print(
        "\nshare of validation rows with missing o3_aqi_state_others, per state:",
    )
    print(
        valid.groupby("state", observed=True)["o3_aqi_state_others"]
        .apply(lambda s: s.isna().mean())
        .to_string()
    )

    # ---- 8e. what do the models rely on?
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), squeeze=False)
    # Ridge: standardised coefficients; size = effect per 1 std of the feature.
    ridge_best = fitted["ridge"].best_estimator_
    coefs = pd.Series(
        ridge_best[-1].coef_, index=ridge_best[:-1].get_feature_names_out(X_train.columns)
    )
    coefs.reindex(coefs.abs().sort_values().index).tail(15).plot.barh(ax=axes[0, 0])
    axes[0, 0].set(title="Ridge: standardised coefficients (top 15)")
    # XGBoost gain: how much splits on a feature reduced loss on average.
    gain = pd.Series(fitted["xgboost"].get_booster().get_score(importance_type="gain"))
    gain.sort_values().tail(15).plot.barh(ax=axes[0, 1])
    axes[0, 1].set(title="XGBoost: feature importance (gain, top 15)")
    fig.tight_layout()
    eda.save_fig(fig, "feature_importance")

    # ------------------------------ 9. weather features (later, no code yet)
    # Placeholder for the meteostat experiment, once pollution-only models are done:
    #   1. station coordinates (EPA AQS site list joined on state/county/site codes)
    #   2. daily weather per station with meteostat, cached to data/processed/
    #   3. merge on station_id + date, using only weather up to day t (no leakage)
    #   4. re-run sections 2-8 with and without weather and compare

    # ------------------- 10. final test evaluation (run once, at the very end)
    # Only after model choices and hyperparameters are frozen on the validation
    # year. Ideally refit on train + valid before scoring the test set.
    # Serious-project equivalent: `just run evaluate --split test`.
    # X_test, y_test = features.split_xy(test)
    # test_summary, test_per_station = evaluation.evaluate_models(
    #     fitted, X_test, y_test, test[config.STATION_ID]
    # )
    # if save_artifacts:
    #     test_summary.rename_axis("model").reset_index().to_csv(
    #         config.TABLES_DIR / "metrics_test_summary.csv", index=False
    #     )
    #     test_per_station.to_csv(config.TABLES_DIR / "metrics_test_stations.csv", index=False)
    # print(test_summary.round(3).to_string())

    log.info("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nrows", type=int, default=None, help="only read N raw rows when rebuilding"
    )
    parser.add_argument(
        "--sample-stations", type=int, default=None, help="keep a random N-station subset"
    )
    parser.add_argument(
        "--save-artifacts", action="store_true", help="write parquet/joblib/csv like the CLI"
    )
    parser.add_argument(
        "--no-tune-xgb", action="store_true", help="skip the XGBoost hyperparameter search"
    )
    parser.add_argument(
        "--n-trials", type=int, default=config.N_TRIALS, help="random-search trials for XGBoost"
    )
    parser.add_argument(
        "--min-days", type=int, default=config.MIN_DAYS, help="min validation days per station"
    )
    parser.add_argument(
        "--backtest-years",
        type=int,
        nargs="+",
        default=list(config.BACKTEST_YEARS),
        help="years for the rolling backtest",
    )
    args = parser.parse_args()
    main(
        nrows=args.nrows,
        sample_stations=args.sample_stations,
        save_artifacts=args.save_artifacts,
        tune_xgb=not args.no_tune_xgb,
        n_trials=args.n_trials,
        min_days=args.min_days,
        backtest_years=args.backtest_years,
    )
