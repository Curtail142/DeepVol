
from pathlib import Path

import pandas as pd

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
