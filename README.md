# MLOps Batch Job - Signal Generation

A deterministic Python pipeline that computes a rolling-mean-based trading signal from CSV price data and outputs structured metrics as JSON.

## Project Structure

```
mlops_task/
  run.py              # pipeline entry point
  config.yaml         # seed, window, version
  data.csv            # input price dataset (10k rows)
  requirements.txt    # Python deps
  Dockerfile          # python:3.9-slim container
  metrics.json        # output from a successful run
  run.log             # log from a successful run
  README.md
```

## Quick Start  - Local

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pipeline
python run.py --input data.csv --config config.yaml --output metrics.json --log-file run.log
```

## Quick Start  - Docker

```bash
# Build the image
docker build -t mlops-task .

# Run the container
docker run --rm mlops-task
```

The container prints the final `metrics.json` to stdout and exits with code 0 on success.

## CLI Arguments

| Argument      | Required | Description                       |
|---------------|----------|-----------------------------------|
| `--input`     | Yes      | Path to input CSV file            |
| `--config`    | Yes      | Path to config YAML file          |
| `--output`    | Yes      | Path to output metrics JSON file  |
| `--log-file`  | Yes      | Path to log file                  |

**No hardcoded paths**  - every file path is supplied via CLI arguments.

## Pipeline Steps

1. **Logging setup** - Console + file logger, `timestamp | level | message` format.
2. **Config validation** - Checks `seed` (int), `window` (positive int), `version` (non-empty string).
3. **Data validation** - File existence, CSV parse, non-empty, `close` column present.
4. **Rolling mean** - `close.rolling(window).mean()`. First `window-1` rows are NaN (expected).
5. **Signal generation** - `1` if `close > rolling_mean`, else `0`. NaN rows excluded.
6. **Metrics** - Writes `metrics.json` and logs summary.

## How the Pipeline Works

1. **Config**  - `config.yaml` sets three things: a random seed so results are
   reproducible, a window size for the rolling average, and a version tag that
   gets stamped into the output JSON.

2. **Rolling Mean**  - The pipeline computes a simple moving average over the
   last `window` closing prices. The first few rows don't have enough history
   to compute an average, so they come out as NaN and are skipped  - this is
   intentional, not a bug.

3. **Signal** - For every row that has a valid rolling mean, the pipeline
   checks: is the closing price above the average? If yes, signal is 1
   (bullish). If no, signal is 0 (neutral/bearish). It's a basic
   trend-following indicator.

4. **Metrics**  - The output JSON tells you how many rows were processed, what
   fraction of them produced a buy signal (signal_rate), and how long the
   whole job took in milliseconds. Same input always produces the same
   signal_rate.

## Example Output

### metrics.json (success)

```json
{
  "version": "v1",
  "rows_processed": 10000,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 33,
  "seed": 42,
  "status": "success"
}
```

### metrics.json (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong"
}
```

> **Note:** `metrics.json` is **always** written  - on both success and error.

## NaN Handling

The rolling mean produces `NaN` for the first `window - 1` rows (e.g., rows 0-3 when `window = 5`). These NaN rows are:

- **Not filled**  - they remain `NaN` in the rolling mean series.
- **Excluded from signal computation**  - only rows with a valid rolling mean get a signal value.
- **Included in `rows_processed`**  - the total row count reflects the full dataset.
- **Excluded from `signal_rate`**  - the mean is computed only on non-NaN signal values.

## Determinism

Given the same `config.yaml` and `data.csv`, every run produces the **same** `signal_rate`, `rows_processed`, and `seed` values. Only `latency_ms` varies (wall-clock time).

## Config Reference

```yaml
seed: 42       # Random seed (integer)  - set via numpy.random.seed()
window: 5      # Rolling mean window size (positive integer)
version: "v1"  # Pipeline version tag (non-empty string)
```

## Error Handling

The pipeline validates inputs at each stage. On any failure:

1. An error `metrics.json` is written with `"status": "error"` and the failure message.
2. The error is logged with full traceback.
3. The process exits with a non-zero exit code.
