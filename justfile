# Linux & macOS: bash with strict mode
set shell :=["bash", "-euo", "pipefail", "-c"]

# Windows: PowerShell
set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Load variables from a .env file if present
set dotenv-load := true

src_dir := "src"

# -----------------------------------------------------------------
# Recipes
# -----------------------------------------------------------------

# List available recipes
default:
  @just --list

# Setup project (Create venv and install dependencies)
setup:
  uv sync

# Re-resolve and upgrade all locked dependencies
upgrade:
  uv lock --upgrade
  uv sync

# Add a dependency. `just add pandas` or `just add --dev pandas`
add *ARGS:
  uv add {{ARGS}}

# Run a pipeline step: `just run clean --nrows 100000`, `just run all`
run *ARGS:
  uv run python -m applied_data_science_ri {{ARGS}}

# Download the raw dataset from Kaggle (needs Kaggle credentials)
download:
  uv run python -m applied_data_science_ri download

# Run the whole pipeline end to end
all *ARGS:
  uv run python -m applied_data_science_ri all {{ARGS}}

# Extra experiments for the report: ablation, backtest, significance tests, model figures
experiments *ARGS:
  uv run python scripts/02_modelling.py --save-artifacts {{ARGS}}

# Lint and check formatting
lint:
  uv run ruff check {{src_dir}}
  uv run ruff format --check {{src_dir}}

# Auto-fix lint issues and format the code
fmt:
  uv run ruff check --fix {{src_dir}}
  uv run ruff format {{src_dir}}

# Export requirements.txt from the lockfile (alternative environment spec)
requirements:
  uv export --no-hashes --no-dev --format requirements-txt -o requirements.txt

# Build the report PDF (needs tectonic)
report:
  cd report && tectonic main.tex
