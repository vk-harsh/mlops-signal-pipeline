"""
MLOps Batch Job - Signal Generation Pipeline

Loads price data from CSV, computes a rolling mean on the 'close' column,
generates a binary signal (1 if close > rolling_mean, else 0), and writes
deterministic metrics to JSON.

Usage:
    python run.py --input data.csv --config config.yaml \
                  --output metrics.json --log-file run.log
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yaml


# --- Helpers ---

def _write_metrics(path: str, payload: dict) -> None:
    """Atomically write *payload* as pretty-printed JSON to *path*."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def _error_metrics(output_path: str, version: str, message: str) -> dict:
    """Build and persist an error-case metrics dict."""
    metrics = {
        "version": version,
        "status": "error",
        "error_message": message,
    }
    _write_metrics(output_path, metrics)
    return metrics


# --- Logging setup ---

def setup_logging(log_file: str) -> logging.Logger:
    """Configure the root logger: console + file, with a standard format."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# --- Load + validate config ---

def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Parse config YAML and validate seed (int), window (positive int), version (str)."""
    logger.info("Loading config from: %s", config_path)

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if cfg is None:
        raise ValueError("Config file is empty or not valid YAML")

    # --- seed ---
    if "seed" not in cfg:
        raise ValueError(
            f"Config missing required field: 'seed' | fields_found={list(cfg.keys())} "
            f"| hint: check config.yaml has 'seed: <integer>' on its own line"
        )
    if not isinstance(cfg["seed"], int):
        raise ValueError(
            f"Config field 'seed' must be an integer, got {type(cfg['seed']).__name__} "
            f"with value={cfg['seed']!r} | hint: remove quotes if seed is wrapped in them"
        )

    # --- window ---
    if "window" not in cfg:
        raise ValueError("Config missing required field: 'window'")
    if not isinstance(cfg["window"], int) or cfg["window"] <= 0:
        raise ValueError(
            f"Config field 'window' must be a positive integer, got {cfg['window']!r}"
        )

    # --- version ---
    if "version" not in cfg:
        raise ValueError("Config missing required field: 'version'")
    if not isinstance(cfg["version"], str) or cfg["version"].strip() == "":
        raise ValueError(
            "Config field 'version' must be a non-empty string"
        )

    logger.info(
        "Config loaded - seed=%d, window=%d, version=%s",
        cfg["seed"], cfg["window"], cfg["version"],
    )
    return cfg


# --- Load + validate dataset ---

def load_data(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Read and validate input CSV. Checks existence, format, non-empty, and 'close' column."""
    logger.info("Loading dataset from: %s", input_path)

    # Existence check
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    # CSV parse
    try:
        df = pd.read_csv(input_path)
    except Exception as exc:
        raise ValueError(f"File is not valid CSV format: {exc}") from exc

    # Empty check
    if len(df) == 0:
        raise ValueError(f"File is empty (zero rows): {input_path}")

    # Column check
    if "close" not in df.columns:
        found = list(df.columns)
        raise ValueError(
            f"Required column 'close' not found in dataset | columns_found={found} "
            f"| hint: check CSV headers for typos or case mismatch (e.g. 'Close' vs 'close')"
        )

    logger.info("Rows loaded: %d", len(df))
    return df


# --- Rolling mean ---

def compute_rolling_mean(
    df: pd.DataFrame, window: int, logger: logging.Logger
) -> pd.Series:
    """Rolling mean of 'close'. First (window-1) rows are NaN and excluded from signal."""
    rolling_mean = df["close"].rolling(window=window).mean()
    nan_count = rolling_mean.isna().sum()
    valid_count = rolling_mean.notna().sum()
    logger.info(
        "Rolling mean computed | window=%d | total_rows=%d | valid_rows=%d | NaN_rows=%d (first %d rows excluded from signal)",
        window, len(df), valid_count, nan_count, window - 1
    )
    return rolling_mean


# --- Signal generation ---

def generate_signal(
    df: pd.DataFrame, rolling_mean: pd.Series, logger: logging.Logger
) -> pd.Series:
    """Binary signal: 1 if close > rolling_mean, 0 otherwise. NaN where rolling_mean is NaN."""
    signal = pd.Series(np.nan, index=df.index)
    valid_mask = rolling_mean.notna()
    signal[valid_mask] = (
        (df.loc[valid_mask, "close"] > rolling_mean[valid_mask])
        .astype(int)
    )
    logger.info("Signal generation complete")
    return signal


# --- Metrics ---

def compute_metrics(
    df: pd.DataFrame,
    signal: pd.Series,
    cfg: dict,
    start_time: float,
    logger: logging.Logger,
) -> dict:
    """Build the final success-case metrics dict."""
    rows_processed = len(df)
    signal_rate = round(float(signal.dropna().mean()), 4)
    latency_ms = int((time.time() - start_time) * 1000)

    metrics = {
        "version": cfg["version"],
        "rows_processed": rows_processed,
        "metric": "signal_rate",
        "value": signal_rate,
        "latency_ms": latency_ms,
        "seed": cfg["seed"],
        "status": "success",
    }

    logger.info(
        "Pipeline results | signal_rate=%.4f | rows_processed=%d | latency_ms=%d | seed=%d | version=%s | status=success",
        signal_rate, rows_processed, latency_ms, cfg["seed"], cfg["version"],
    )
    return metrics


# --- Main pipeline ---

def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="MLOps Batch Job - Signal Generation Pipeline"
    )
    parser.add_argument(
        "--input", required=True, help="Path to input CSV file"
    )
    parser.add_argument(
        "--config", required=True, help="Path to config YAML file"
    )
    parser.add_argument(
        "--output", required=True, help="Path to output metrics JSON file"
    )
    parser.add_argument(
        "--log-file", required=True, help="Path to log file"
    )
    return parser.parse_args()


def main() -> int:
    """
    Orchestrate the full pipeline.

    Returns 0 on success, 1 on any handled failure.
    """
    args = parse_args()

    # Logging
    start_time = time.time()
    logger = setup_logging(args.log_file)
    job_start = datetime.now(timezone.utc).isoformat()
    logger.info("Pipeline kicked off | start_time=%s | input=%s | config=%s", job_start, args.input, args.config)

    # Default version for error metrics before config is loaded
    version = "unknown"

    try:
        # Config
        cfg = load_config(args.config, logger)
        version = cfg["version"]
        np.random.seed(cfg["seed"])

        # Data
        df = load_data(args.input, logger)

        # Rolling mean
        rolling_mean = compute_rolling_mean(df, cfg["window"], logger)

        # Signal
        signal = generate_signal(df, rolling_mean, logger)

        # Metrics
        metrics = compute_metrics(df, signal, cfg, start_time, logger)
        _write_metrics(args.output, metrics)

        logger.info("Job completed successfully")
        logger.info("Job ended at %s", datetime.now(timezone.utc).isoformat())

        # Print final metrics to stdout (Docker requirement)
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:
        logger.error("Pipeline failed: %s", exc, exc_info=True)
        error_metrics = _error_metrics(args.output, version, str(exc))
        logger.info("Error metrics written to %s", args.output)
        logger.info("Job ended at %s (status: error)", datetime.now(timezone.utc).isoformat())

        # Print error metrics to stdout
        print(json.dumps(error_metrics, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())
