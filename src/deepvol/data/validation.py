
import numpy as np
import pandas as pd
from deepvol.config import WINDOW_SECONDS


def validate_train_labels(df: pd.DataFrame) -> None:
    """Validate training label values and business keys."""

    columns = ["stock_id", "time_id", "target"]

    if df.empty:
        raise ValueError("Training dataset is empty")

    if df[columns].isna().any().any():
        raise ValueError("Training data contains null values")

    for column in columns:

        values = df[column]

        if (
            not pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)
        ):
            raise ValueError(f"{column} must be numeric")

        if not np.isfinite(values).all():
            raise ValueError(f"{column} must be finite")

    for column in ["stock_id", "time_id"]:

        values = df[column]

        if ((values < 0) | (values % 1 != 0)).any():
            raise ValueError(
                f"{column} must contain non-negative integers"
            )

    if df.duplicated(subset=["stock_id", "time_id"]).any():
        raise ValueError("Duplicate stock_id and time_id keys")

    if (df["target"] <= 0).any():
        raise ValueError("Target values must be positive")
    
    

def _validate_market_rows(
    df: pd.DataFrame,
    columns: list[str],
) -> None:

    if df.empty:
        raise ValueError("Market dataset is empty")

    if df[columns].isna().any().any():
        raise ValueError("Market data contains null values")

    for column in columns:

        values = df[column]

        if (
            not pd.api.types.is_numeric_dtype(values)
            or pd.api.types.is_bool_dtype(values)
            or pd.api.types.is_complex_dtype(values)
        ):
            raise ValueError(f"{column} must be numeric")

        if not np.isfinite(values).all():
            raise ValueError(f"{column} must be finite")

    for column in ["time_id", "seconds_in_bucket"]:

        values = df[column]

        if ((values < 0) | (values % 1 != 0)).any():
            raise ValueError(
                f"{column} must contain non-negative integers"
            )

    if (df["seconds_in_bucket"] >= WINDOW_SECONDS).any():
        raise ValueError("seconds_in_bucket exceeds window")




def validate_book(df: pd.DataFrame) -> None:

    columns = [
        "time_id",
        "seconds_in_bucket",
        "bid_price1",
        "ask_price1",
        "bid_size1",
        "ask_size1",
    ]

    _validate_market_rows(df, columns)

    if (df[["bid_price1", "ask_price1"]] <= 0).any().any():
        raise ValueError("Book prices must be positive")

    if (df[["bid_size1", "ask_size1"]] < 0).any().any():
        raise ValueError("Book sizes cannot be negative")

    total_size = df["bid_size1"] + df["ask_size1"]

    if (total_size <= 0).any():
        raise ValueError("Total book size must be positive")



def validate_trade(df: pd.DataFrame) -> None:

    columns = [
        "time_id",
        "seconds_in_bucket",
        "price",
        "size",
        "order_count",
    ]

    _validate_market_rows(df, columns)

    if (df["price"] <= 0).any():
        raise ValueError("Trade prices must be positive")

    if (df["size"] < 0).any():
        raise ValueError("Trade size cannot be negative")

    orders = df["order_count"]

    if ((orders < 0) | (orders % 1 != 0)).any():
        raise ValueError(
            "Order count must contain non-negative integers"
        )
