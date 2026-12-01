"""Runnable conversion of notebooks/01_data_exploration.ipynb.

First look at the raw US Pollution data, before writing any cleaning code. Runs
every check from the notebook and prints the findings; reusable pieces live in
applied_data_science_ri.eda (+ applied_data_science_ri.cleaning.audit).

Questions:
  1. What does the data look like, and how much memory does it use?
  2. Why do some station-days appear on several rows?
  3. How many values are missing?
  4. Does each pollutant use a single unit?
  5. Are there impossible values (e.g. negatives)?
  6. How many stations are there, and over what period?
  7. Are all "states" really US states? Which stations have huge duplicate groups?

Usage:
    uv run python scripts/01_data_exploration.py [--nrows N]
"""

from __future__ import annotations

import argparse

import pandas as pd

from applied_data_science_ri import cleaning, config, eda

pd.set_option("display.max_columns", None)

# Use a sample while exploring; NROWS=None loads the full file (~1.7M rows).
# The file is sorted by date, so a sample only covers the first couple of years.


def main(nrows: int | None = None) -> None:
    raw_path = config.RAW_DIR / config.RAW_FILENAME
    df = pd.read_csv(raw_path, nrows=nrows)

    print("=== 0. What the data looks like ===")
    print("shape:", df.shape)
    print(df.head().to_string())
    df.info(memory_usage="deep")
    # The first column is just the old row index; `cleaning` drops it.
    # Repeated text (State, County, units...) can be stored as `category`.
    # Full data-quality audit (dtype / % missing / unique / min / max):
    print(cleaning.audit(df).to_string())

    print("\n=== 1. Duplicated station-days ===")
    station_day = eda.RAW_STATION_DAY
    rows_per_station_day = df.groupby(station_day).size()
    print("rows per station-day -> number of station-days:")
    print(rows_per_station_day.value_counts().sort_index().to_string())
    if (rows_per_station_day > 1).any():
        # Look at one station-day that appears more than once
        example = rows_per_station_day[rows_per_station_day > 1].index[0]
        print("example duplicated station-day:", example)
        print(df.set_index(station_day).sort_index().loc[example].to_string())
    # Which columns actually change between the duplicated rows?
    # (tells us how to collapse the duplicates into one row per station and day)
    n_unique = df.groupby(station_day).nunique()
    print("\nfraction of station-days where each column differs, top 10:")
    print((n_unique > 1).mean().sort_values(ascending=False).head(10).to_string())
    # Stations with the very large duplicate groups (32+ rows per day)?
    print("\nstations with 32+ rows per station-day:")
    print(eda.large_duplicate_groups(df, min_rows=32).to_string())

    print("\n=== 2. Missing values ===")
    print(eda.missing_values(df).to_string())

    print("\n=== 3. Units ===")
    for col, units in eda.check_units(df).items():
        print(col, "->", units)

    print("\n=== 4. Impossible values ===")
    print(df.describe().T.to_string())
    print("\nnegative entries per measurement column:")
    print(eda.negative_values(df).to_string())

    print("\n=== 5. Stations and time span ===")
    df["Date Local"] = pd.to_datetime(df["Date Local"])
    summary = eda.station_summary(df)
    print("Stations:", summary["stations"])
    print("States:", summary["states"])
    print("From", summary["start"], "to", summary["end"])
    print("\nnumber of days with data per station:")
    print(pd.Series(summary["days_per_station"]).to_string())

    print("\n=== 6. Two follow-up checks ===")
    print("all 'states', sorted:", eda.states(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nrows", type=int, default=None, help="only read the first N rows (quick sample)"
    )
    args = parser.parse_args()
    main(nrows=args.nrows)
