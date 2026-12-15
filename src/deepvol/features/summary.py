
import pandas as pd
from deepvol.data.validation import validate_trade
from deepvol.config import WINDOW_SECONDS
from deepvol.features.book import add_book_features
from deepvol.features.volatility import (
    add_log_returns,
    realized_volatility,
)


def summarize_book(df: pd.DataFrame) -> pd.DataFrame:
    """Generate order-book summary features for one stock."""

    book = add_book_features(df)
    book = add_log_returns(book)

    # Full-window features

    full = book.groupby("time_id").agg(
        wap_mean=("wap", "mean"),
        wap_std=("wap", "std"),
        spread_mean=("spread", "mean"),
        spread_std=("spread", "std"),
        imbalance_mean=("imbalance", "mean"),
        imbalance_std=("imbalance", "std"),
        bid_size_mean=("bid_size1", "mean"),
        ask_size_mean=("ask_size1", "mean"),
        book_updates=("seconds_in_bucket", "count"),
        rv_current=("log_return", realized_volatility),
    ).reset_index()

    # Recent 300-second features

    recent = book[
        book["seconds_in_bucket"] >= WINDOW_SECONDS - 300
    ]

    recent_features = recent.groupby("time_id").agg(
        spread_mean_last300=("spread", "mean"),
        imbalance_mean_last300=("imbalance", "mean"),
        bid_size_mean_last300=("bid_size1", "mean"),
        ask_size_mean_last300=("ask_size1", "mean"),
        book_updates_last300=("seconds_in_bucket", "count"),
        rv_last300=("log_return", realized_volatility),
    ).reset_index()

    # Combine full and recent features

    return full.merge(
        recent_features,
        on="time_id",
        how="left",
        validate="one_to_one",
    )



def summarize_trade(df: pd.DataFrame) -> pd.DataFrame:
    """Generate trade summary features for one stock."""

    validate_trade(df)

    # Full-window features

    full = df.groupby("time_id").agg(
        trade_price_mean=("price", "mean"),
        trade_size_sum=("size", "sum"),
        trade_size_mean=("size", "mean"),
        trade_order_count=("order_count", "sum"),
        trade_count=("seconds_in_bucket", "count"),
    ).reset_index()

    # Recent 300-second features

    recent = df[
        df["seconds_in_bucket"] >= WINDOW_SECONDS - 300
    ]

    recent_features = recent.groupby("time_id").agg(
        trade_size_sum_last300=("size", "sum"),
        trade_count_last300=("seconds_in_bucket", "count"),
    ).reset_index()

    # Combine full and recent features

    return full.merge(
        recent_features,
        on="time_id",
        how="left",
        validate="one_to_one",
    )
