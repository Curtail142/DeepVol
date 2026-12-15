
import numpy as np
import pandas as pd


MARKET_SOURCE_FEATURES = [
    "rv_current",
    "wap_mean",
    "wap_std",
    "spread_mean",
    "spread_std",
    "imbalance_mean",
    "imbalance_std",
    "bid_size_mean",
    "ask_size_mean",
    "book_updates",
    "trade_size_sum",
    "trade_size_mean",
    "trade_count",
    "rv_last300",
    "spread_mean_last300",
    "imbalance_mean_last300",
    "bid_size_mean_last300",
    "ask_size_mean_last300",
    "book_updates_last300",
    "trade_size_sum_last300",
    "trade_count_last300",
]


MARKET_FEATURES = [
    f"other_stocks_{feature}_mean"
    for feature in MARKET_SOURCE_FEATURES
]


def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate leave-one-stock-out market features."""

    keys = ["stock_id", "time_id"]

    required_columns = set(
        keys + MARKET_SOURCE_FEATURES
    )

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("Market dataset is empty")

    if df[keys].isna().any().any():
        raise ValueError("Market keys contain null values")

    if df.duplicated(subset=keys).any():
        raise ValueError("Duplicate stock_id and time_id keys")

    result = df.copy()

    # Preserve original zero-imputation convention

    values = result[MARKET_SOURCE_FEATURES].fillna(0)

    values = values.astype(float)

    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Market features must be finite")

    result[MARKET_SOURCE_FEATURES] = values

    # Calculate group totals for all 21 features

    group_sums = values.groupby(
        result["time_id"]
    ).transform("sum")

    # Count stocks within each market period

    group_counts = result.groupby(
        "time_id"
    )["stock_id"].transform("size")

    # Avoid division by zero for single-stock periods

    denominator = (group_counts - 1).clip(lower=1)

    # Exclude the current stock from the market averages

    market_values = (
        group_sums - values
    ).div(denominator, axis=0)

    market_values.columns = MARKET_FEATURES

    result[MARKET_FEATURES] = market_values

    return result
