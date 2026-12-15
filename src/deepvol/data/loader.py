
from pathlib import Path
from deepvol.data.validation import (
    validate_train_labels,
    validate_book,
    validate_trade,
)

import pandas as pd


def load_train(data_dir: str | Path) -> pd.DataFrame:
    """Load and validate the training labels."""

    file_path = Path(data_dir) / "train.csv"

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Training file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = {"stock_id", "time_id", "target"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )
    validate_train_labels(df)

    return df



def _load_stock_partition(
    data_dir: str | Path,
    dataset: str,
    stock_id: int,
    required_columns: set[str],
) -> pd.DataFrame:
    """Load and validate a stock-level Parquet partition."""

    partition_path = (
        Path(data_dir)
        / dataset
        / f"stock_id={stock_id}"
    )

    if not partition_path.is_dir():
        raise FileNotFoundError(
            f"Partition not found: {partition_path}"
        )

    df = pd.read_parquet(
        partition_path,
        engine="pyarrow",
    )

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    return df


def load_book(
    data_dir: str | Path,
    stock_id: int,
) -> pd.DataFrame:
    """Load order-book data for a particular stock."""

    required_columns = {
        "time_id",
        "seconds_in_bucket",
        "bid_price1",
        "ask_price1",
        "bid_size1",
        "ask_size1",
    }

    df = _load_stock_partition(
        data_dir,
        "book_train.parquet",
        stock_id,
        required_columns,
    )

    validate_book(df)

    return df


def load_trade(
    data_dir: str | Path,
    stock_id: int,
) -> pd.DataFrame:
    """Load trade data for a particular stock."""

    required_columns = {
        "time_id",
        "seconds_in_bucket",
        "price",
        "size",
        "order_count",
    }

    df = _load_stock_partition(
        data_dir,
        "trade_train.parquet",
        stock_id,
        required_columns,
    )

    validate_trade(df)

    return df

