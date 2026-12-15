
import numpy as np
import pandas as pd


def add_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate log returns within each market period."""

    required_columns = {
        "time_id",
        "seconds_in_bucket",
        "wap",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    result = df.copy()

    if result.empty:
        raise ValueError("Market dataset is empty")

    wap = result["wap"]

    if (
        not pd.api.types.is_numeric_dtype(wap)
        or pd.api.types.is_bool_dtype(wap)
        or pd.api.types.is_complex_dtype(wap)
    ):
        raise ValueError("WAP must be numeric")

    if wap.isna().any() or not np.isfinite(wap).all():
        raise ValueError("WAP must be finite")

    if (wap <= 0).any():
        raise ValueError("WAP must be positive")

    result = result.sort_values(
        ["time_id", "seconds_in_bucket"],
        kind="stable",
    ).reset_index(drop=True)

    result["log_return"] = (
        np.log(result["wap"])
        .groupby(result["time_id"])
        .diff()
    )

    return result


def realized_volatility(log_returns: pd.Series) -> float:
    """Calculate realized volatility from log returns."""

    values = log_returns.dropna().to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Log returns must be finite")

    return float(np.sqrt(np.sum(values ** 2)))
