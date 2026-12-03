"""Glue code that chains the pipeline stages.

Each stage reads the artefact of the previous one from disk and writes its own, so
stages can be re-run independently (e.g. iterate on models without re-cleaning).

    download -> data/raw/*.csv
    clean    -> data/processed/pollution_clean.parquet
    features -> data/processed/features.parquet
    eda      -> report/figures/*.png
    train    -> models/*.joblib        (--final: models/final/*.joblib, train + valid)
    evaluate -> report/tables/metrics_<split>.csv
"""

import pandas as pd

from . import cleaning, config, data, eda, evaluation, features, models
from .utils import log, memory_usage_mb, timer


def run_download(force: bool = False) -> None:
    data.download_raw_data(force=force)


def run_clean(nrows: int | None = None) -> None:
    with timer("load raw"):
        raw = data.load_raw(nrows=nrows)
    log.info("Raw data: %s rows, %.0f MB", f"{len(raw):,}", memory_usage_mb(raw))
    cleaning.audit(raw).to_csv(config.TABLES_DIR / "raw_audit.csv")
    with timer("clean"):
        clean = cleaning.clean(raw)
    data.save_parquet(clean, config.CLEAN_FILE)


def run_eda() -> None:
    eda.run_eda(data.load_parquet(config.CLEAN_FILE))


def run_features() -> None:
    clean = data.load_parquet(config.CLEAN_FILE)
    with timer("features"):
        feats = features.build_features(clean)
    data.save_parquet(feats, config.FEATURES_FILE)


XGB_TUNING_FILE = config.TABLES_DIR / "xgb_tuning.csv"
FINAL = "final/"  # final models (trained on train + valid) live in models/final/


def run_train(final: bool = False) -> None:
    """Tune and fit every model on the training years.

    With ``final=True``, refit on train + validation years (2000-2014) for the test
    evaluation, reusing the XGBoost settings already chosen (xgb_tuning.csv); the
    models are saved to models/final/ so the validation models are kept.
    """
    feats = data.load_parquet(config.FEATURES_FILE)
    train, valid, _test = models.temporal_split(feats)
    if final:
        # both parts are sorted by date and valid comes after train, so this stays sorted
        train = pd.concat([train, valid], ignore_index=True)
    X_train, y_train = features.split_xy(train)

    # XGBoost hyperparameter search first (notebook 6b), then train everything (7).
    xgb_params = None
    if config.TUNE_XGB and final:
        if not XGB_TUNING_FILE.exists():
            raise FileNotFoundError(f"{XGB_TUNING_FILE} not found. Run `train` first.")
        best = models.best_xgb_params(pd.read_csv(XGB_TUNING_FILE))
        xgb_params = {**config.XGB_PARAMS, **best}
    elif config.TUNE_XGB:
        xgb_params, trials = models.tuned_xgb_params(X_train, y_train)
        trials.to_csv(XGB_TUNING_FILE, index=False)
    if xgb_params:
        log.info("XGBoost params: %s", xgb_params)

    with timer("training"):
        fitted = models.train_all(X_train, y_train, xgb_params=xgb_params, save=False)
    for name, model in fitted.items():
        models.save_model(model, FINAL + name if final else name)


def run_evaluate(split: str = "valid") -> None:
    """Evaluate the saved models on ``valid`` (model selection) or ``test`` (final, once).

    ``valid`` uses the models trained on the training years; ``test`` uses the final
    models refitted on train + valid (``train --final``). Saves the per-model summary
    (metrics_<split>.csv) and the per-station scores (metrics_<split>_stations.csv).
    Per-station scoring needs the station ids, which split_xy drops, so they are
    taken from the split DataFrame.
    """
    feats = data.load_parquet(config.FEATURES_FILE)
    train, valid, test = models.temporal_split(feats)
    if split == "test":
        part, history, prefix = test, pd.concat([train, valid]), FINAL
        if not (config.MODELS_DIR / FINAL).exists():
            raise FileNotFoundError("Final models not found. Run `train --final` first.")
    else:
        part, history, prefix = valid, train, ""
    X, y = features.split_xy(part)
    stations = part[config.STATION_ID]
    fitted = {name: models.load_model(prefix + name) for name in models.get_models()}
    # Seasonal climatology baseline: learned from the same years as the models.
    climatology = models.climatology_forecast(history, part)

    summary, per_station = evaluation.evaluate_models(
        fitted, X, y, stations, extra_preds={"climatology": climatology}
    )
    summary.rename_axis("model").reset_index().to_csv(
        config.TABLES_DIR / f"metrics_{split}.csv", index=False
    )
    per_station.to_csv(config.TABLES_DIR / f"metrics_{split}_stations.csv", index=False)
    log.info("\n%s", summary.to_string())


def run_all(nrows: int | None = None) -> None:
    config.ensure_dirs()
    run_download()
    run_clean(nrows=nrows)
    run_eda()
    run_features()
    run_train()
    run_evaluate("valid")
