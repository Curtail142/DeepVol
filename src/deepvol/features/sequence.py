
import numpy as np
import pandas as pd

from deepvol.config import (
    BIN_SECONDS,
    SEQUENCE_LENGTH,
    NUM_FEATURES,
)

from deepvol.data.validation import validate_trade
from deepvol.features.book import add_book_features


SEQUENCE_FEATURES = [
    "wap",
    "spread",
    "imbalance",
    "bid_size",
    "ask_size",
    "book_activity",
    "trade_volume",
    "trade_activity",
]


def create_stock_sequences(
    book: pd.DataFrame,
    trades: pd.DataFrame,
    stock_id: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Generate temporal sequences for a single stock."""

    book = add_book_features(book)

    validate_trade(trades)
    trades = trades.copy()

    # A. Assign observations to time bins

    book["time_bin"] = (
        book["seconds_in_bucket"] // BIN_SECONDS
    ).astype(int)

    trades["time_bin"] = (
        trades["seconds_in_bucket"] // BIN_SECONDS
    ).astype(int)

    # B. Aggregate order-book observations

    keys = ["time_id", "time_bin"]

    book_bins = book.groupby(keys).agg(
        wap=("wap", "mean"),
        spread=("spread", "mean"),
        imbalance=("imbalance", "mean"),
        bid_size=("bid_size1", "mean"),
        ask_size=("ask_size1", "mean"),
        book_activity=("seconds_in_bucket", "count"),
    )

    # C. Aggregate trade observations

    trade_bins = trades.groupby(keys).agg(
        trade_volume=("size", "sum"),
        trade_activity=("seconds_in_bucket", "count"),
    )

    # D. Create the complete time-bin grid

    time_ids = sorted(book["time_id"].unique())

    grid = pd.MultiIndex.from_product(
        [time_ids, range(SEQUENCE_LENGTH)],
        names=keys,
    )

    combined = book_bins.reindex(grid).join(
        trade_bins.reindex(grid),
        how="left",
        validate="one_to_one",
    )

    # E. Carry the most recent book state forward

    book_columns = [
        "wap",
        "spread",
        "imbalance",
        "bid_size",
        "ask_size",
    ]

    combined[book_columns] = (
        combined.groupby(level="time_id")[book_columns]
        .ffill()
    )

    # F. Handle remaining missing observations

    combined = combined.fillna({
        "wap": 1.0,
        "spread": 0,
        "imbalance": 0,
        "bid_size": 0,
        "ask_size": 0,
        "book_activity": 0,
        "trade_volume": 0,
        "trade_activity": 0,
    })

    # G. Convert into a three-dimensional tensor

    sequences = combined[SEQUENCE_FEATURES].to_numpy(
        dtype=np.float32
    )

    sequences = sequences.reshape(
        len(time_ids),
        SEQUENCE_LENGTH,
        NUM_FEATURES,
    )

    # H. Record the identity of each sequence

    metadata = pd.DataFrame({
        "stock_id": stock_id,
        "time_id": time_ids,
    })

    return sequences, metadata
