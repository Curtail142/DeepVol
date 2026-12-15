
import numpy as np
import pandas as pd
import pytest

from deepvol.features.book import add_book_features


@pytest.fixture
def book_data():
    return pd.DataFrame({
        "time_id": [100, 100],
        "seconds_in_bucket": [0, 10],
        "bid_price1": [0.99, 1.00],
        "ask_price1": [1.01, 1.02],
        "bid_size1": [100, 200],
        "ask_size1": [150, 200],
    })


def test_wap(book_data):

    result = add_book_features(book_data)

    np.testing.assert_allclose(
        result["wap"],
        [0.998, 1.010],
        rtol=0,
        atol=1e-10,
    )


def test_spread(book_data):

    result = add_book_features(book_data)

    np.testing.assert_allclose(
        result["spread"],
        [0.02, 0.02],
        rtol=0,
        atol=1e-10,
    )


def test_imbalance(book_data):

    result = add_book_features(book_data)

    np.testing.assert_allclose(
        result["imbalance"],
        [-0.20, 0.0],
        rtol=0,
        atol=1e-10,
    )


def test_original_data_unchanged(book_data):

    original = book_data.copy(deep=True)

    add_book_features(book_data)

    pd.testing.assert_frame_equal(book_data, original)


def test_invalid_book_features(book_data):

    invalid_data = book_data.assign(
        bid_size1=0,
        ask_size1=0,
    )

    with pytest.raises(
        ValueError,
        match="Total book size must be positive",
    ):
        add_book_features(invalid_data)
