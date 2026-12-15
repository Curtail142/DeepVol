
import pandas as pd

from deepvol.data.validation import validate_book


def add_book_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate WAP, bid-ask spread and order-book imbalance."""

    validate_book(df)

    result = df.copy()

    bid_price = result["bid_price1"].astype(float)
    ask_price = result["ask_price1"].astype(float)

    bid_size = result["bid_size1"].astype(float)
    ask_size = result["ask_size1"].astype(float)

    total_size = bid_size + ask_size

    result["wap"] = (
        bid_price * ask_size
        + ask_price * bid_size
    ) / total_size

    result["spread"] = ask_price - bid_price

    result["imbalance"] = (
        bid_size - ask_size
    ) / total_size

    return result
