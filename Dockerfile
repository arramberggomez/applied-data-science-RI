# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# US Air Quality (applied-data-science-ri) — production image
#
# Base: plain Ubuntu 24.04 LTS. The image is self-contained and runs anywhere Docker runs. Python 3.14 itself is provided
# by uv (pinned in .python-version), matching `requires-python = ">=3.14"`.
# ---------------------------------------------------------------------------

FROM ubuntu:24.04

# --- uv, copied from its official image (no curl/pip bootstrapping) ----------
COPY --from=ghcr.io/astral-sh/uv:0.12.10 /uv /uvx /bin/

# --- just (Casey.Just), the project's task runner ----------------------------
# `just` recipes wrap `uv run python -m applied_data_science_ri ...`; `just` itself
# needs `bash` (present on Ubuntu). NOTE: the image ships a NON-DEV environment
# (`uv sync --no-dev`); recipes needing dev packages require a sync (see README).
COPY --from=ghcr.io/casey/just:1.58.0 /just /bin/just

# --- environment -------------------------------------------------------------
ENV DEBIAN_FRONTEND=noninteractive \
    # keep the virtualenv inside the project dir; it is what we run
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    # fail instead of silently re-resolving; uv.lock is committed
    UV_FROZEN=1 \
    # pre-compile bytecode for faster container starts; copy (not symlink) for a portable venv
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    # uv fetches its own CPython 3.14 if the base image lacks it
    UV_PYTHON_DOWNLOADS=automatic \
    # ship a NON-DEV environment; `uv run` must not silently re-sync dev groups.
    # dev recipes (`just lint`/`just fmt`/`just setup`) sync explicitly (see README).
    UV_NO_SYNC=1 \
    # put the project venv first on PATH -> `python` == /app/.venv/bin/python
    PATH=/app/.venv/bin:/usr/local/bin:/usr/bin:/bin \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # headless rendering for matplotlib/seaborn figures
    MPLBACKEND=Agg \
    HOME=/app

# --- system packages ---------------------------------------------------------
# ca-certificates: HTTPS to Kaggle + uv's Python downloads. Nothing else needed;
# all Python packages ship binary wheels (numpy/pandas/scipy/xgboost, ...).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- non-root user -----------------------------------------------------------
# Numeric uid/gid (no /etc/passwd entry needed); 10001 is an unprivileged id.
# Switching before installing means everything below is created by this user,
# so no `chown -R` layer is needed (it would duplicate the whole venv).
RUN chown 10001:10001 /app
USER 10001:10001

# --- dependencies (cached layer: only rebuilds when the lockfile changes) ----
# HOME=/app, so uv's cache is /app/.cache/uv: mount it there so it stays out of the image.
COPY --chown=10001:10001 pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/app/.cache/uv,uid=10001,gid=10001 \
    uv sync --frozen --no-install-project --no-dev

# --- project source + install the package itself -----------------------------
COPY --chown=10001:10001 . .
RUN --mount=type=cache,target=/app/.cache/uv,uid=10001,gid=10001 \
    uv sync --frozen --no-dev

# Pipeline writes outputs into these dirs; they are mounted as volumes at runtime.
RUN mkdir -p data/raw data/processed models report/figures report/tables

# Persist generated artefacts across runs (named volumes via docker compose).
#   data/              raw + processed parquet    (git-ignored, reproducible)
#   models/            fitted .joblib estimators  (git-ignored, reproducible)
#   report/figures,    generated figures + tables (report/main.tex is NOT a volume,
#   report/tables      so a rebuilt image always has the current report source)
VOLUME ["/app/data", "/app/models", "/app/report/figures", "/app/report/tables"]

# Fail fast if the package didn't install.
# (kept before CMD; build-time sanity is in `docker build`, run-time is CMD)
ENTRYPOINT ["python", "-m", "applied_data_science_ri"]

# Default action; override e.g. `docker compose run app download`, `... train`, `... evaluate`.
CMD ["all"]
