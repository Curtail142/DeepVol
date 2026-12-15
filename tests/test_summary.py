
import numpy as np
import pandas as pd
import pytest

from deepvol.features.summary import (
    summarize_book,
    summarize_trade,
)

@pytest.fixture
def book_data():
    return pd.DataFrame({
        "time_id": [100, 100, 100, 100, 200],
        "seconds_in_bucket": [0, 100, 300, 400, 0],
        "bid_price1": [0.99, 1.01, 1.03, 1.05, 0.98],
        "ask_price1": [1.01, 1.03, 1.05, 1.07, 1.00],
        "bid_size1": [100, 200, 300, 400, 100],
        "ask_size1": [100, 200, 300, 400, 100],
    })


def test_summary_shape(book_data):

    result = summarize_book(book_data)

    assert result.shape == (2, 17)
    assert result["time_id"].is_unique


def test_full_window_features(book_data):

    result = summarize_book(book_data)
    row = result.set_index("time_id").loc[100]

    assert row["wap_mean"] == pytest.approx(1.03)
    assert row["wap_std"] == pytest.approx(
        0.0258198889747161
    )

    assert row["spread_mean"] == pytest.approx(0.02)
    assert row["spread_std"] == pytest.approx(0.0)

    assert row["imbalance_mean"] == pytest.approx(0.0)
    assert row["imbalance_std"] == pytest.approx(0.0)

    assert row["bid_size_mean"] == pytest.approx(250)
    assert row["ask_size_mean"] == pytest.approx(250)

    assert row["book_updates"] == 4

    expected_rv = np.sqrt(
        np.log(1.02 / 1.00) ** 2
        + np.log(1.04 / 1.02) ** 2
        + np.log(1.06 / 1.04) ** 2
    )

    assert row["rv_current"] == pytest.approx(
        expected_rv
    )


def test_recent_window_features(book_data):

    result = summarize_book(book_data)
    row = result.set_index("time_id").loc[100]

    assert row["spread_mean_last300"] == pytest.approx(
        0.02
    )

    assert row["imbalance_mean_last300"] == pytest.approx(
        0.0
    )

    assert row["bid_size_mean_last300"] == pytest.approx(
        350
    )

    assert row["ask_size_mean_last300"] == pytest.approx(
        350
    )

    assert row["book_updates_last300"] == 2

    expected_rv = np.sqrt(
        np.log(1.04 / 1.02) ** 2
        + np.log(1.06 / 1.04) ** 2
    )

    assert row["rv_last300"] == pytest.approx(
        expected_rv
    )


def test_missing_recent_window(book_data):

    result = summarize_book(book_data)
    row = result.set_index("time_id").loc[200]

    recent_columns = [
        "spread_mean_last300",
        "imbalance_mean_last300",
        "bid_size_mean_last300",
        "ask_size_mean_last300",
        "book_updates_last300",
        "rv_last300",
    ]

    assert row[recent_columns].isna().all()


def test_single_observation(book_data):

    result = summarize_book(book_data)
    row = result.set_index("time_id").loc[200]

    assert row["book_updates"] == 1
    assert row["rv_current"] == 0.0
    assert pd.isna(row["wap_std"])


def test_summary_original_data_unchanged(book_data):

    original = book_data.copy(deep=True)

    summarize_book(book_data)

    pd.testing.assert_frame_equal(book_data, original)



@pytest.fixture
def trade_data():
    return pd.DataFrame({
        "time_id": [100, 100, 100, 100, 200],
        "seconds_in_bucket": [0, 299, 300, 599, 100],
        "price": [1.00, 1.02, 1.04, 1.06, 0.98],
        "size": [100, 200, 300, 400, 50],
        "order_count": [1, 2, 3, 4, 1],
    })


def test_trade_summary_shape(trade_data):

    result = summarize_trade(trade_data)

    assert result.shape == (2, 8)
    assert result["time_id"].is_unique


def test_trade_full_window(trade_data):

    result = summarize_trade(trade_data)
    row = result.set_index("time_id").loc[100]

    assert row["trade_price_mean"] == pytest.approx(1.03)
    assert row["trade_size_sum"] == 1000
    assert row["trade_size_mean"] == pytest.approx(250)
    assert row["trade_order_count"] == 10
    assert row["trade_count"] == 4


def test_trade_recent_window(trade_data):

    result = summarize_trade(trade_data)
    row = result.set_index("time_id").loc[100]

    assert row["trade_size_sum_last300"] == 700
    assert row["trade_count_last300"] == 2


def test_trade_missing_recent_window(trade_data):

    result = summarize_trade(trade_data)
    row = result.set_index("time_id").loc[200]

    assert pd.isna(row["trade_size_sum_last300"])
    assert pd.isna(row["trade_count_last300"])

    assert row["trade_size_sum"] == 50
    assert row["trade_count"] == 1


def test_trade_original_data_unchanged(trade_data):

    original = trade_data.copy(deep=True)

    summarize_trade(trade_data)

    pd.testing.assert_frame_equal(
        trade_data, original
    )
