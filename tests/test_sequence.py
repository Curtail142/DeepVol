
import numpy as np
import pandas as pd
import pytest

from deepvol.features.sequence import (
    create_stock_sequences,
    SEQUENCE_FEATURES,
)


@pytest.fixture
def market_data():

    book = pd.DataFrame({
        "time_id": [100, 100, 100, 100, 200],
        "seconds_in_bucket": [0, 9, 20, 599, 20],
        "bid_price1": [0.99, 1.01, 1.03, 1.05, 1.99],
        "ask_price1": [1.01, 1.03, 1.05, 1.07, 2.01],
        "bid_size1": [100, 200, 300, 400, 500],
        "ask_size1": [100, 200, 300, 400, 500],
    })

    trades = pd.DataFrame({
        "time_id": [100, 100, 100, 100, 200],
        "seconds_in_bucket": [9, 10, 19, 599, 0],
        "price": [1.00, 1.01, 1.02, 1.06, 2.00],
        "size": [100, 200, 300, 400, 50],
        "order_count": [1, 2, 3, 4, 1],
    })

    return book, trades


def test_sequence_shape(market_data):

    book, trades = market_data

    sequences, metadata = create_stock_sequences(
        book, trades, stock_id=0
    )

    assert sequences.shape == (2, 60, 8)
    assert sequences.dtype == np.float32

    assert metadata.shape == (2, 2)
    assert metadata["stock_id"].tolist() == [0, 0]
    assert metadata["time_id"].tolist() == [100, 200]

    assert np.isfinite(sequences).all()


def test_bin_aggregation(market_data):

    book, trades = market_data

    sequences, _ = create_stock_sequences(
        book, trades, stock_id=0
    )

    expected = [
        1.01,   # WAP
        0.02,   # Spread
        0.0,    # Imbalance
        150,    # Bid size
        150,    # Ask size
        2,      # Book activity
        100,    # Trade volume
        1,      # Trade activity
    ]

    np.testing.assert_allclose(
        sequences[0, 0, :],
        expected,
        rtol=0,
        atol=1e-6,
    )


def test_trade_only_bin(market_data):

    book, trades = market_data

    sequences, _ = create_stock_sequences(
        book, trades, stock_id=0
    )

    volume = SEQUENCE_FEATURES.index("trade_volume")
    activity = SEQUENCE_FEATURES.index("trade_activity")
    book_count = SEQUENCE_FEATURES.index("book_activity")

    assert sequences[0, 1, volume] == 500
    assert sequences[0, 1, activity] == 2
    assert sequences[0, 1, book_count] == 0



def test_forward_fill(market_data):

    book, trades = market_data

    sequences, _ = create_stock_sequences(
        book, trades, stock_id=0
    )

    wap = SEQUENCE_FEATURES.index("wap")
    activity = SEQUENCE_FEATURES.index("book_activity")

    assert sequences[0, 1, wap] == pytest.approx(1.01)
    assert sequences[0, 3, wap] == pytest.approx(1.04)
    assert sequences[0, 58, wap] == pytest.approx(1.04)
    assert sequences[0, 59, wap] == pytest.approx(1.06)

    assert sequences[0, 3, activity] == 0


def test_market_period_isolation(market_data):

    book, trades = market_data

    sequences, _ = create_stock_sequences(
        book, trades, stock_id=0
    )

    expected_initial_bin = [
        1.0,  # Neutral WAP
        0.0,  # Spread
        0.0,  # Imbalance
        0.0,  # Bid size
        0.0,  # Ask size
        0.0,  # Book activity
        50,   # Trade volume
        1,    # Trade activity
    ]

    np.testing.assert_allclose(
        sequences[1, 0, :],
        expected_initial_bin,
    )

    assert sequences[1, 2, 0] == pytest.approx(2.0)


def test_trade_volume_conservation(market_data):

    book, trades = market_data

    sequences, _ = create_stock_sequences(
        book, trades, stock_id=0
    )

    volume = SEQUENCE_FEATURES.index("trade_volume")

    assert sequences[0, :, volume].sum() == 1000
    assert sequences[1, :, volume].sum() == 50

    assert (
        sequences[:, :, volume].sum()
        == trades["size"].sum()
    )


def test_sequence_original_data_unchanged(market_data):

    book, trades = market_data

    original_book = book.copy(deep=True)
    original_trades = trades.copy(deep=True)

    create_stock_sequences(book, trades, stock_id=0)

    pd.testing.assert_frame_equal(book, original_book)
    pd.testing.assert_frame_equal(trades, original_trades)


def test_invalid_sequence_trade_data(market_data):

    book, trades = market_data

    invalid_trades = trades.assign(size=-100)

    with pytest.raises(
        ValueError, match="size cannot be negative"
    ):
        create_stock_sequences(
            book, invalid_trades, stock_id=0
        )
