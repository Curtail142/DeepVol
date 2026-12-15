
from pathlib import Path

import pandas as pd
import numpy as np

from deepvol.config import SEQUENCE_LENGTH, NUM_FEATURES

from deepvol.features.sequence import create_stock_sequences

from deepvol.data.loader import (
    load_train,
    load_book,
    load_trade,
)

from deepvol.features.summary import (
    summarize_book,
    summarize_trade,
)


def build_stock_features(
    data_dir: str | Path,
    stock_id: int,
) -> pd.DataFrame:
    """Build summary features for a single stock."""

    book = load_book(data_dir, stock_id)
    trade = load_trade(data_dir, stock_id)

    book_features = summarize_book(book)
    trade_features = summarize_trade(trade)

    features = book_features.merge(
        trade_features,
        on="time_id",
        how="left",
        validate="one_to_one",
    )

    features["stock_id"] = stock_id

    return features



def build_training_dataset(
    data_dir: str | Path,
) -> pd.DataFrame:
    """Build the ANN training dataset for all stocks."""

    train = load_train(data_dir)

    stock_ids = sorted(train["stock_id"].unique())

    all_features = []

    for stock_id in stock_ids:

        stock_features = build_stock_features(
            data_dir,
            int(stock_id),
        )

        all_features.append(stock_features)

    features = pd.concat(
        all_features,
        ignore_index=True,
    )

    keys = ["stock_id", "time_id"]

    data = train.merge(
        features,
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (data["_merge"] != "both").any():
        raise ValueError(
            "Missing features for training labels"
        )

    data = data.drop(columns=["_merge"])

    feature_columns = [
        col for col in features.columns
        if col not in keys
    ]

    data[feature_columns] = (
        data[feature_columns].fillna(0)
    )

    data = data.rename(
        columns={"target": "target_rv_next"}
    )

    return data



def build_sequence_dataset(
    data_dir: str | Path,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Build temporal sequences aligned with training labels."""

    train = load_train(data_dir).reset_index(drop=True)

    keys = ["stock_id", "time_id"]

    # Allocate the complete output tensor

    sequences = np.empty(
        (
            len(train),
            SEQUENCE_LENGTH,
            NUM_FEATURES,
        ),
        dtype=np.float32,
    )

    stock_ids = sorted(train["stock_id"].unique())

    for stock_id in stock_ids:

        # Load one stock at a time

        book = load_book(data_dir, int(stock_id))
        trades = load_trade(data_dir, int(stock_id))

        stock_sequences, metadata = create_stock_sequences(
            book,
            trades,
            int(stock_id),
        )

        # Record each generated sequence position

        metadata = metadata.assign(
            sequence_index=np.arange(len(metadata))
        )

        # Identify the original training row positions

        labels = train.loc[
            train["stock_id"] == stock_id,
            keys,
        ].copy()

        labels["row_position"] = labels.index

        # Match labels to generated sequences

        matched = labels.merge(
            metadata,
            on=keys,
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        if (matched["_merge"] != "both").any():
            raise ValueError(
                f"Missing sequences for stock {stock_id}"
            )

        # Place sequences in the correct output positions

        row_positions = matched[
            "row_position"
        ].to_numpy(dtype=np.intp)

        sequence_indices = matched[
            "sequence_index"
        ].to_numpy(dtype=np.intp)

        sequences[row_positions] = (
            stock_sequences[sequence_indices]
        )

    # Build metadata in the same order as the tensor

    metadata = train[
        ["stock_id", "time_id", "target"]
    ].rename(
        columns={"target": "target_rv_next"}
    )

    return sequences, metadata
